"""Harness for the (incrementally) fused backward, contract v2 (no save_v), vs fp64 reference.

    R_ILV=1 python benchmarks/uma_fused/test_bwd_fused.py --capture $UMA_CAP2K --layer 1
    R_ILV=1 python benchmarks/uma_fused/test_bwd_fused.py --capture $UMA_CAP16K --layer 1 --max-edges 200000
    R_ILV=1 python benchmarks/uma_fused/test_bwd_fused.py --capture $UMA_CAP16K --layer 1 --no-ref

Stage 1 (current): dDinv from save_z / save_g (dinv_v2.py, Triton) instead of the saved v.
"""
import argparse
import os
import sys

import torch
import cutlass.cute as cute

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import ORDER, cu, prepare  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_fwd import block_fwd_host  # noqa: E402
from dynamis_model.nnp.uma_fused.dinv_v2 import dinv_v2  # noqa: E402
from dynamis_model.nnp.uma_fused.node_bwd import _dinv_kernel, build_csr, node_bwd_tables, _TABLES  # noqa: E402
from dynamis_model.nnp.uma_fused.reference_bwd import edge_block_backward_reference  # noqa: E402


def timeit(fn, n=20):
    for _ in range(3):
        fn()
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
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--nw", type=int, default=8)
    ap.add_argument("--stage", default="dzda", choices=("dinv", "dzda"))
    ap.add_argument("--probe", type=int, default=0, help="fused kernel ablation bits: 1 no dh epilogue work, "
                    "2 no da stores, 4 producers without loads (results invalid; timing only)")
    args = ap.parse_args()
    assert os.environ.get("R_ILV"), "contract v2: run with R_ILV=1"
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=True, save=True)
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    H, C = L["H"], L["C"]
    w = R.EdgeBlockWeights(H=H, C=C, **{k: v.to(dev) for k, v in L["weights"].items()})
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    a = tuple(cu(inp[k]) for k in ORDER) + (nsm,)
    fwd = cute.compile(block_fwd_host, *a, 0, True)
    fwd(*a)
    torch.cuda.synchronize()
    x = L["x"].to(dev)
    torch.manual_seed(0)
    dOut = torch.randn(x.shape[0], 9, C, device=dev)
    perm = inp["_perm"].to(dev)
    orig = perm.to(torch.int32).contiguous()
    valid = perm >= 0
    Vh = [w.V0.half().contiguous(), w.V1.half().contiguous(), w.V2.half().contiguous()]
    c0 = w.c0.float().contiguous()
    dO16 = dOut.half().contiguous()

    if args.stage == "dzda":
        return stage_dzda(args, inp, w, dOut, x, E, Ep, nsm, orig, valid)

    def run_dinv():
        return dinv_v2(inp["save_z"], inp["save_g"], dO16, inp["tile_nodes"], inp["slot"], orig, *Vh, c0, E, nw=args.nw)
    ddinv = run_dinv()
    torch.cuda.synchronize()
    bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
    for lo, hi in ((0, 1), (1, 4), (4, 9)):
        bd[lo:hi, lo:hi] = True
    if not args.no_ref:
        g = torch.load(os.path.join(args.capture, "graph.pt"))
        ei = g["edge_index"].to(dev)
        D, Di, rad = g["wigner"].to(dev), g["wigner_inv_env"].to(dev), L["radial"].to(dev)
        if args.max_edges:
            n = args.max_edges
            ei, D, Di, rad = ei[:, :n], D[:n], Di[:n], rad[:n]
        _, _, rdDinv, _ = edge_block_backward_reference(x.double(), ei, D.double(), Di.double(), rad.double(),
                                                        w.to(torch.float64), dOut.double())
        rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
        k = ddinv.view(E, 9, 9)
        print(f"dDinv v2 (blk-diag) rel err vs fp64: {rel(k[:, bd], rdDinv[:, bd]):.2e}; "
              f"off-block max |.| {k[:, ~bd].abs().max().item():.1e}")
    o2 = run_dinv()
    torch.cuda.synchronize()
    print("bitwise reproducible:", torch.equal(ddinv, o2))
    # old dDinv kernel (saved v) for timing comparison
    node_bwd_tables(x.device)
    rr_t, lb_t, lfm_t = _TABLES[x.device]
    csr = build_csr(inp["src"], inp["tgt"], valid, x.shape[0])
    old = torch.empty(E, 81, device=dev)

    def run_old():
        _dinv_kernel[(x.shape[0],)](dOut, inp["save_v"], lfm_t, lb_t, orig, csr[2], csr[3], old, C=C, PREC="tf32",
                                    NST=3, num_warps=1)
    print(f"E={E} tiles={Ep // 128}: dDinv v2 {timeit(run_dinv):.3f} ms | old dDinv (saved v) {timeit(run_old):.3f} ms")


def stage_dzda(args, inp, w, dOut, x, E, Ep, nsm, orig, valid):
    """fused dz -> dh (on chip) -> da (cute_block_bwd_fused) vs the old two kernels, then node_bwd -> grads"""
    import time
    from test_block_fwd import ilv_alloc
    from dynamis_model.nnp.uma_fused.cute_block_bwd_fused import bwd_fused_host
    from dynamis_model.nnp.uma_fused.cute_block_bwd_dz import DH_COLS, bwd_dz_host
    from dynamis_model.nnp.uma_fused.cute_block_bwd_da import DY_COLS, bwd_da_host
    from dynamis_model.nnp.uma_fused.node_bwd import node_bwd
    dev, H, C = "cuda", w.H, w.C
    h = lambda t: t.half().contiguous()  # noqa: E731
    wts = [h(w.V2.T), h(w.V1.T), h(w.V0.T), h(w.W2.T), h(w.W1.T), h(w.W0.T)]
    dO16 = dOut.half().contiguous()
    da_f = torch.zeros(Ep // 128, DY_COLS // 16, 128, 16, device=dev, dtype=torch.float16)
    dg = torch.zeros(nsm * 2 * 64 * 128, device=dev)
    af = tuple(cu(t) for t in wts + [dO16, inp["tgt"], inp["dinv"], inp["save_z"], inp["save_g"], da_f, dg]) + (nsm,)
    t0 = time.time()
    kf = cute.compile(bwd_fused_host, *af, args.probe)
    print(f"fused compile {time.time() - t0:.1f}s")
    kf(*af)
    torch.cuda.synchronize()
    # old chain for reference da
    def pad_rows(m, rows=256):
        o = torch.zeros(rows, m.shape[1], device=dev, dtype=torch.float16)
        o[: m.shape[0]] = m.half()
        return o
    V1t, V2t, V0t = w.V1.T, w.V2.T, w.V0.T
    dh = ilv_alloc(Ep, DH_COLS, torch.float16, dev)
    dgo = ilv_alloc(Ep, 2 * H, torch.float32, dev)
    ab = tuple(cu(t) for t in (pad_rows(V1t[:256]), pad_rows(V1t[256:]), pad_rows(V2t[:128]), pad_rows(V2t[128:]),
                               pad_rows(V0t[:256]), pad_rows(V0t[256:]), dO16, inp["tgt"], inp["dinv"],
                               inp["save_z"], inp["save_g"], dh, dgo)) + (nsm,)
    bdz = cute.compile(bwd_dz_host, *ab, 0)
    bdz(*ab)
    Wt = {0: w.W0.T, 1: w.W1.T, 2: w.W2.T}
    first = {0: 0, 1: 3, 2: 7}
    blk_of = lambda Rr: 0 if Rr < 3 else (1 if Rr < 7 else 2)  # noqa: E731
    bs = [Wt[blk_of(Rr)][256 * (Rr - first[blk_of(Rr)]): 256 * (Rr - first[blk_of(Rr)] + 1)].half().contiguous()
          for Rr in range(9)]
    da_o = torch.zeros(Ep // 128, DY_COLS // 16, 128, 16, device=dev, dtype=torch.float16)
    a2 = tuple(cu(t) for t in bs) + tuple(cu(t) for t in (dh, inp["tgt"], da_o)) + (nsm,)
    bda = cute.compile(bwd_da_host, *a2, 0)
    bda(*a2)
    torch.cuda.synchronize()
    from test_block_fwd import ilv_rows
    A, B = ilv_rows(da_f)[valid].float(), ilv_rows(da_o)[valid].float()
    print(f"da fused vs old chain: rel {((A - B).norm() / B.norm()).item():.2e}  max abs {(A - B).abs().max().item():.2e}")
    csr = build_csr(inp["src"], inp["tgt"], valid, x.shape[0])
    xf = x.float().contiguous()
    r_rows = ilv_rows(inp["r"]).contiguous() if inp["r"].dim() == 4 else inp["r"]   # node_bwd reads row-major radial
    dx_k, drad_k, ddp_k, ddinv_k = node_bwd(xf, inp["d"], da_f, r_rows, csr, dOut, inp["save_v"], orig=orig, num_out=E)
    if not args.no_ref:
        g = torch.load(os.path.join(args.capture, "graph.pt"))
        ei = g["edge_index"].to(dev)
        L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
        D, Di, rad = g["wigner"].to(dev), g["wigner_inv_env"].to(dev), L["radial"].to(dev)
        if args.max_edges:
            n = args.max_edges
            ei, D, Di, rad = ei[:, :n], D[:n], Di[:n], rad[:n]
        rdx, rdD, rdDinv, rdrad = edge_block_backward_reference(x.double(), ei, D.double(), Di.double(), rad.double(),
                                                                w.to(torch.float64), dOut.double())
        rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
        bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
        for lo, hi in ((0, 1), (1, 4), (4, 9)):
            bd[lo:hi, lo:hi] = True
        print(f"dx {rel(dx_k, rdx):.2e} | dD {rel(ddp_k.sum(1).view(E, 9, 9)[:, bd], rdD[:, bd]):.2e} | "
              f"dradial {rel(drad_k, rdrad):.2e} | dDinv {rel(ddinv_k.view(E, 9, 9)[:, bd], rdDinv[:, bd]):.2e}")
    o1 = da_f.clone()
    kf(*af)
    torch.cuda.synchronize()
    print("fused da bitwise reproducible:", torch.equal(o1, da_f))
    print(f"E={E}: fused dz+da {timeit(lambda: kf(*af)):.3f} ms | old bwd_dz {timeit(lambda: bdz(*ab)):.3f} "
          f"+ bwd_da {timeit(lambda: bda(*a2)):.3f} ms")


if __name__ == "__main__":
    main()
