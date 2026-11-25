"""m=1 chain with tensor-core inverse rotation + node reduction (cute_m1_tc.py).

    python benchmarks/uma_fused/test_cute_m1_tc.py --capture $SCRATCH/uma_capture [--max-edges N]
"""

import argparse
import os
import time

import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.cute_m1_kouter import w_col_perm
from dynamis_model.nnp.uma_fused.cute_m1_tc import MAX_SLOTS, m1tc_host


def cu(t):
    return from_dlpack(t, assumed_align=16)


def node_tiles(tgt, max_edges=128, max_slots=MAX_SLOTS):
    """Pack whole target segments into tiles. Returns perm (-1 = pad), slot, tile_nodes."""
    t = tgt.cpu()
    E = t.numel()
    brk = torch.nonzero(t[1:] != t[:-1]).flatten() + 1
    starts = torch.cat([torch.tensor([0]), brk]).tolist()
    ends = starts[1:] + [E]
    tiles, cur, n_e = [], [], 0
    for s, e in zip(starts, ends):
        ln = e - s
        assert ln <= max_edges, f"target degree {ln} > {max_edges}"
        if n_e + ln > max_edges or len(cur) == max_slots:
            tiles.append(cur)
            cur, n_e = [], 0
        cur.append((s, e))
        n_e += ln
    tiles.append(cur)
    if len(tiles) % 2:
        tiles.append([])
    nt = len(tiles)
    perm = torch.full((nt * max_edges,), -1, dtype=torch.long)
    slot = torch.zeros(nt * max_edges, dtype=torch.int32)
    tnodes = torch.full((nt, max_slots), -1, dtype=torch.int32)
    for ti, segs in enumerate(tiles):
        p = ti * max_edges
        for si, (s, e) in enumerate(segs):
            perm[p:p + e - s] = torch.arange(s, e)
            slot[p:p + e - s] = si
            tnodes[ti, si] = int(t[s])
            p += e - s
    return perm, slot, tnodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--probe", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    ei = g["edge_index"].to(dev)
    D = g["wigner"].to(dev).reshape(-1, 81)
    Dinv = g["wigner_inv_env"].to(dev).reshape(-1, 81)
    rad = L["radial"].to(dev)
    if args.max_edges:
        ei, D, Dinv, rad = ei[:, :args.max_edges], D[:args.max_edges], Dinv[:args.max_edges], rad[:args.max_edges]
    x = L["x"].to(dev)
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    E, H, N = ei.shape[1], w.H, x.shape[0]

    # FP16 storage of x and radial (as in the kernel)
    x16 = x.half().contiguous()
    rad16 = rad.half()
    a0, _, _ = R.rotate_pack(x, ei[0], ei[1], D.view(E, 9, 9), rad)
    gate = torch.sigmoid(a0 @ w.W0.T + w.b0)[:, : 2 * H].view(E, 2, H)
    G = gate[:, [0, 1, 0, 1]].reshape(E, 4 * H)
    _, a1, a2 = R.rotate_pack(x16.float(), ei[0], ei[1], D.view(E, 9, 9), rad16.float())
    W16 = w.W1.half()
    V16 = w.V1.half()
    g1 = (((a1.half().float() @ W16.float().T) * G).half().float()) @ V16.float().T
    G2 = gate[:, [1, 1]].reshape(E, 2 * H)
    W2_16, V2_16 = w.W2.half(), w.V2.half()
    g2 = (((a2.half().float() @ W2_16.float().T) * G2).half().float()) @ V2_16.float().T
    _, a1_64, a2_64 = R.rotate_pack(x.double(), ei[0], ei[1], D.view(E, 9, 9).double(), rad.double())
    g1_64 = ((a1_64 @ w.W1.double().T) * G.double()) @ w.V1.double().T
    g2_64 = ((a2_64 @ w.W2.double().T) * G2.double()) @ w.V2.double().T

    def m12_nodes(gg1, gg2):
        z0 = torch.zeros(E, 3 * H, device=dev, dtype=gg1.dtype)
        return R.unpack_rotate_scatter(z0, gg1, gg2, Dinv.view(E, 9, 9).to(gg1.dtype), ei[1], N)

    ref = m12_nodes(g1, g2)
    ref64 = m12_nodes(g1_64, g2_64)

    perm, slot, tnodes = node_tiles(ei[1])
    Ep = perm.numel()
    pc = perm.clamp_min(0).to(dev)
    padm = (perm >= 0).to(dev)

    def P(t, fill=0):
        out = t[pc].clone()
        out[~padm] = fill
        return out.contiguous()

    src = P(ei[0]).to(torch.int32)
    tgt = P(ei[1]).to(torch.int32)
    Dp, Dinvp, Rp, Gp, G2p = P(D), P(Dinv), P(rad16), P(G), P(G2)
    perm2 = []
    for kt in range(8):
        half, cch = kt // 4, kt % 4
        for row in (0, 1):
            perm2 += [row * 256 + half * 128 + cch * 32 + i for i in range(32)]
    W2p = torch.zeros(512, 512, device=dev, dtype=torch.float16)
    W2p[:256] = W2_16[:, perm2]
    slot = slot.to(dev).contiguous()
    tnodes = tnodes.to(dev).contiguous()
    W16p = W16[:, w_col_perm()].contiguous()
    out = torch.zeros(Ep, 4 * H, device=dev)
    node_out = torch.zeros(N, 9, H, device=dev)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"E={E} -> {Ep // 128} node-aligned tiles (fill {E / Ep:.0%})")

    a = (cu(x16), cu(src), cu(tgt), cu(Dp), cu(Rp), cu(W16p), cu(V16.contiguous()), cu(Gp), cu(out),
         cu(W2p), cu(V2_16.contiguous()), cu(G2p),
         cu(Dinvp), cu(slot), cu(tnodes), cu(node_out), nsm)
    t0 = time.time()
    fn = cute.compile(m1tc_host, *a, args.probe)
    print(f"compile {time.time()-t0:.1f}s")
    fn(*a)
    torch.cuda.synchronize()
    rel = lambda p, q: ((p.double() - q.double()).norm() / q.double().norm()).item()
    print(f"node msgs (m=1 + m=2 rows): rel err vs same-rounding ref {rel(node_out, ref):.2e}   vs fp64 {rel(node_out, ref64):.2e}")
    # determinism
    n1 = node_out.clone()
    fn(*a)
    torch.cuda.synchronize()
    print(f"bitwise reproducible: {torch.equal(n1, node_out)}")
    for _ in range(3):
        fn(*a)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        fn(*a)
    e.record()
    torch.cuda.synchronize()
    print(f"m1 chain + TC rotate/reduce: {s.elapsed_time(e) / 10:.3f} ms")


if __name__ == "__main__":
    main()
