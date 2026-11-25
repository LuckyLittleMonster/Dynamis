"""m=1 chain with on-chip A production vs reference, on captured real data.

    python benchmarks/uma_fused/test_cute_m1_fused.py --capture $SCRATCH/uma_capture [--layer 1]
"""

import argparse
import os
import time

import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.cute_m1_fused import m1_host, w_col_perm
from dynamis_model.nnp.uma_fused.cute_m1_kouter import m1k_host


def cu(t):
    return from_dlpack(t, assumed_align=16)


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--seg", action="store_true", help="segmented-reduce epilogue (with --kouter)")
    ap.add_argument("--kouter", action="store_true", help="K-outer single-pass kernel")
    ap.add_argument("--probe", type=int, default=0, help="timing probe (1: no gather, 2: no gather/radial)")
    ap.add_argument("--r16", action="store_true", help="fp16 radial")
    ap.add_argument("--x16", action="store_true", help="fp16 node table")
    ap.add_argument("--max-edges", type=int, default=0, help="truncate E (debug)")
    args = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    ei = g["edge_index"].to(dev)
    D = g["wigner"].to(dev)
    rad = L["radial"].to(dev)
    if args.max_edges:
        ei, D, rad = ei[:, : args.max_edges], D[: args.max_edges], rad[: args.max_edges]
    x = L["x"].to(dev).contiguous()
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    E = ei.shape[1]
    Ep = (E + 255) // 256 * 256  # whole tile pairs (2-CTA clusters)
    pad = Ep - E
    src = torch.nn.functional.pad(ei[0], (0, pad)).to(torch.int32).contiguous()
    tgt = torch.nn.functional.pad(ei[1], (0, pad)).to(torch.int32).contiguous()
    Dp = torch.nn.functional.pad(D.reshape(E, 81), (0, 0, 0, pad)).contiguous()
    if args.r16:
        rad = rad.half().float()
    Rp = torch.nn.functional.pad(rad, (0, 0, 0, pad)).contiguous()
    if args.r16:
        Rp = Rp.half()

    # reference pieces (fp32), gate for the m=1 rows
    a0, a1, _ = R.rotate_pack(x, ei[0], ei[1], D, rad)
    H = w.H
    gate = torch.sigmoid(a0 @ w.W0.T + w.b0)[:, : 2 * H].view(E, 2, H)
    G = gate[:, [0, 1, 0, 1]].reshape(E, 4 * H)
    Gp = torch.nn.functional.pad(G, (0, 0, 0, pad)).contiguous()
    W16 = w.W1.half().contiguous()
    W16p = W16[:, w_col_perm()].contiguous()
    x16 = x.half().contiguous() if args.x16 else x
    V16 = w.V1.half().contiguous()
    a1_ref = R.rotate_pack(x16.float(), ei[0], ei[1], D, rad)[1] if args.x16 else a1
    h = a1_ref.half().float() @ W16.float().T
    z = (h * G).half().float()
    ref = z @ V16.float().T
    ref64 = ((a1.double() @ w.W1.double().T) * G.double()) @ w.V1.double().T

    out = torch.zeros(Ep, 4 * H, device=dev)
    # warp-segment ids (edges grouped by target; segments restart every 32 edges)
    tg = tgt.long()
    head = torch.ones(Ep, dtype=torch.bool, device=dev)
    head[1:] = tg[1:] != tg[:-1]
    head[::32] = True
    wseg = (torch.cumsum(head.int(), 0) - 1).to(torch.int32).contiguous()
    n_wseg = int(head.sum())
    part = torch.zeros(n_wseg, 9, H, device=dev)
    seg_node = tg[head]
    Dinv = g["wigner_inv_env"].to(dev).reshape(-1, 81)[: E]
    Dinvp = torch.nn.functional.pad(Dinv, (0, 0, 0, pad)).contiguous()
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    t0 = time.time()
    fn = cute.compile(m1k_host if args.kouter else m1_host, cu(x16), cu(src), cu(tgt), cu(Dp), cu(Rp), cu(W16p), cu(V16), cu(Gp), cu(out), *((cu(Dinvp), cu(wseg), cu(part), nsm) if args.kouter else ()), args.probe, *((args.seg,) if args.kouter else ()))
    print(f"E={E} (padded {Ep})  compile {time.time()-t0:.1f}s")
    a = (cu(x16), cu(src), cu(tgt), cu(Dp), cu(Rp), cu(W16p), cu(V16), cu(Gp), cu(out)) + ((cu(Dinvp), cu(wseg), cu(part), nsm) if args.kouter else ())
    fn(*a)
    torch.cuda.synchronize()
    rel = lambda p, q: ((p.double() - q.double()).norm() / q.double().norm()).item()
    if args.seg:
        # node messages from the m=1 rows only: reference = rotate back g1 rows and scatter
        N = x.shape[0]
        def m1_nodes(g1):
            z0 = torch.zeros(E, 3 * H, device=dev, dtype=g1.dtype)
            z2 = torch.zeros(E, 2 * H, device=dev, dtype=g1.dtype)
            return R.unpack_rotate_scatter(z0, g1, z2, Dinv.view(E, 9, 9).to(g1.dtype), ei[1], N)
        node_ref = m1_nodes(ref)
        node_ref64 = m1_nodes(ref64)
        node = torch.zeros(N, 9, H, device=dev).index_add_(0, seg_node, part)
        if args.debug:
            g1v = torch.nn.functional.pad(ref, (0, 0, 0, pad)).view(Ep, 4, H)  # rows M3..M6
            Dv = Dinvp.view(Ep, 9, 9)
            contrib = torch.zeros(Ep, 9, H, device=dev)
            for r_, lr in enumerate((3, 7, 1, 5)):
                rows = range(1, 4) if lr in (1, 3) else range(4, 9)
                for i_ in rows:
                    contrib[:, i_] += Dv[:, i_, lr, None] * g1v[:, r_]
            pexp = torch.zeros_like(part).index_add_(0, wseg.long(), contrib)
            for i_ in range(9):
                print(f"   P row {i_}: rel err {rel(part[:, i_], pexp[:, i_]) if pexp[:, i_].norm() > 0 else float(part[:, i_].norm()):.2e}")
            bad = ((part - pexp).abs().amax(dim=(1, 2)) > 1e-2 * pexp.abs().amax()).nonzero().flatten()
            print("   bad segments:", bad[:10].tolist(), "of", n_wseg)
            segs_len = torch.bincount(wseg.long())
            print("   their lengths:", segs_len[bad[:10]].tolist())
        print(f"node msgs (m=1 rows): rel err vs same-rounding ref {rel(node, node_ref):.2e}   vs fp64 {rel(node, node_ref64):.2e}")
    else:
        o = out[:E]
        print(f"rel err vs same-rounding reference: {rel(o, ref):.2e}   vs fp64: {rel(o, ref64):.2e}")
    ms = timeit(lambda: fn(*a))
    flop = 2 * Ep * (1024 * 512 + 512 * 512)
    print(f"fused m1 chain (A produced on chip): {ms:.3f} ms  {flop/ms/1e9:.0f} TFLOP/s")


if __name__ == "__main__":
    main()
