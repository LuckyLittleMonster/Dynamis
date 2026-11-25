"""Backward chain: fused fwd (save) -> bwd part 1 (dh) -> bwd part 2 (dY, dradial, dD), vs fp64.

    TILE_LOCAL=1 python benchmarks/uma_fused/test_bwd_da.py --capture $SCRATCH/uma_capture [--max-edges N]
"""
import argparse
import os
import sys
import time

import torch
import cutlass.cute as cute

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import ORDER, cu, ilv_alloc, ilv_rows, prepare  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_fwd import block_fwd_host  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_bwd_dz import DH_COLS, bwd_dz_host  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_bwd_da import DY_COLS, bwd_da_host  # noqa: E402
from dynamis_model.nnp.uma_fused.node_bwd import build_csr, node_bwd  # noqa: E402
from dynamis_model.nnp.uma_fused.reference_bwd import edge_block_backward_reference  # noqa: E402


def timeit(fn, args, n=20):
    for _ in range(3):
        fn(*args)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn(*args)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--probe", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=True)
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    H, C = L["H"], L["C"]
    w = R.EdgeBlockWeights(H=H, C=C, **{k: v.to(dev) for k, v in L["weights"].items()})
    inp.update(save_z=ilv_alloc(Ep, 9 * H, torch.float16, dev), save_g=ilv_alloc(Ep, 2 * H, torch.float16, dev),
               save_v=torch.zeros(Ep, 9 * C, device=dev, dtype=torch.float16))
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    a = tuple(cu(inp[k]) for k in ORDER) + (nsm,)
    fwd = cute.compile(block_fwd_host, *a, 0, True)
    fwd(*a)

    def pad_rows(m, rows=256):
        o = torch.zeros(rows, m.shape[1], device=dev, dtype=torch.float16)
        o[: m.shape[0]] = m.half()
        return o
    x = L["x"].to(dev)
    torch.manual_seed(0)
    dOut = torch.randn(x.shape[0], 9, C, device=dev)
    V1t, V2t, V0t = w.V1.T, w.V2.T, w.V0.T
    b = dict(b1a=pad_rows(V1t[:256]), b1b=pad_rows(V1t[256:]), b2a=pad_rows(V2t[:128]), b2b=pad_rows(V2t[128:]),
             b0a=pad_rows(V0t[:256]), b0b=pad_rows(V0t[256:]), dout=dOut.half().contiguous(), tgt=inp["tgt"],
             dinv=inp["dinv"], save_z=inp["save_z"], save_g=inp["save_g"],
             dh=ilv_alloc(Ep, DH_COLS, torch.float16, dev), dg=ilv_alloc(Ep, 2 * H, torch.float32, dev))
    ab = tuple(cu(b[k]) for k in ("b1a", "b1b", "b2a", "b2b", "b0a", "b0b", "dout", "tgt", "dinv",
                                  "save_z", "save_g", "dh", "dg")) + (nsm,)
    bdz = cute.compile(bwd_dz_host, *ab, 0)
    bdz(*ab)

    # part 2: B_R = rows of W_m^T for M-row R
    Wt = {0: w.W0.T, 1: w.W1.T, 2: w.W2.T}  # [a cols, dh cols]
    first = {0: 0, 1: 3, 2: 7}
    blk_of = lambda Rr: 0 if Rr < 3 else (1 if Rr < 7 else 2)  # noqa: E731
    bs = [Wt[blk_of(Rr)][256 * (Rr - first[blk_of(Rr)]): 256 * (Rr - first[blk_of(Rr)] + 1)].half().contiguous()
          for Rr in range(9)]
    c2 = dict(dh=b["dh"], tgt=inp["tgt"], da=torch.zeros(Ep // 128, DY_COLS // 16, 128, 16, device=dev, dtype=torch.float16))
    a2 = tuple(cu(t) for t in bs) + tuple(cu(c2[k]) for k in ("dh", "tgt", "da")) + (nsm,)
    t0 = time.time()
    bda = cute.compile(bwd_da_host, *a2, args.probe)
    print(f"E={E} tiles={Ep // 128}; part-2 compile {time.time() - t0:.1f}s")
    bda(*a2)
    torch.cuda.synchronize()
    perm0 = inp["_perm"].to(dev)
    csr = build_csr(inp["src"], inp["tgt"], perm0 >= 0, x.shape[0])
    xf = x.float().contiguous()
    nb = lambda: node_bwd(xf, inp["d"], c2["da"], inp["r"], csr, dOut, inp["save_v"])  # noqa: E731
    dx_k, drad_k, ddp_k, ddinv_k = nb()
    torch.cuda.synchronize()

    perm = inp["_perm"].to(dev)
    valid = perm >= 0
    if not args.no_ref:
        g = torch.load(os.path.join(args.capture, "graph.pt"))
        ei = g["edge_index"].to(dev)
        D, Di, rad = g["wigner"].to(dev), g["wigner_inv_env"].to(dev), L["radial"].to(dev)
        if args.max_edges:
            n = args.max_edges
            ei, D, Di, rad = ei[:, :n], D[:n], Di[:n], rad[:n]
        rdx, rdD, rdDinv, rdrad = edge_block_backward_reference(x.double(), ei, D.double(), Di.double(), rad.double(),
                                                           w.to(torch.float64), dOut.double())
        pv = perm[valid]
        rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
        bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
        for lo, hi in ((0, 1), (1, 4), (4, 9)):
            bd[lo:hi, lo:hi] = True
        dD = ddp_k.sum(1).view(Ep, 9, 9)[valid]
        print(f"dD (block-diag)  rel err vs fp64: {rel(dD[:, bd], rdD.view(E, 9, 9)[pv][:, bd]):.2e}")
        print(f"dradial          rel err vs fp64: {rel(drad_k[valid], rdrad[pv]):.2e}")
        print(f"dx               rel err vs fp64: {rel(dx_k, rdx):.2e}")
        print(f"dDinv (blk-diag) rel err vs fp64: {rel(ddinv_k.view(Ep, 9, 9)[valid][:, bd], rdDinv.view(E, 9, 9)[pv][:, bd]):.2e}")
    vm = perm0 >= 0
    bdm = torch.zeros(9, 9, dtype=torch.bool, device=dev)
    for lo, hi in ((0, 1), (1, 4), (4, 9)):
        bdm[lo:hi, lo:hi] = True
    bdm = bdm.view(81)

    def meaningful(da_, dx_, drad_, ddp_, ddinv_):   # node_bwd leaves padding / off-block entries unset
        return (da_, dx_, drad_[vm], ddp_[vm][..., bdm], ddinv_[vm][:, bdm])
    o1 = meaningful(c2["da"].clone(), dx_k, drad_k, ddp_k, ddinv_k)
    bda(*a2)
    o2 = meaningful(c2["da"], *nb())
    torch.cuda.synchronize()
    print("bitwise reproducible:", all(torch.equal(p, q) for p, q in zip(o1, o2)))
    print(f"fwd+save {timeit(fwd, a):.3f} ms | bwd part 1 {timeit(bdz, ab):.3f} ms | bwd part 2 (da) "
          f"{timeit(bda, a2):.3f} ms | node bwd {timeit(lambda: nb(), ()):.3f} ms")


if __name__ == "__main__":
    main()
