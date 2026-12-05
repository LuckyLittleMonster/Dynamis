"""Round 2: split backward (S0 Wt, S1 dz/dh/dDinv, S2 cuBLAS da, S3 node_geo) vs fp64 reference.

    R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/test_split_bwd.py --capture $UMA_CAP2K --layer 1
    ... --capture $UMA_CAP16K --max-edges 200000      (16k correctness)
    ... --capture $UMA_CAP16K --no-ref                (16k timing)

save_z / save_g are produced by torch (fp32 math, FP16 ilv like the fused forward), so no CuTe
compile is needed. --s1 torch|triton selects the S1 implementation (torch = fp32 stand-in).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import ilv_rows, prepare  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.node_bwd import build_csr  # noqa: E402
from dynamis_model.nnp.uma_fused.node_geo import node_geo  # noqa: E402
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


def to_ilv(rows, v=8):
    E, nc = rows.shape
    return rows.view(E // 128, 128, nc // v, v).permute(0, 2, 1, 3).contiguous()


def forward_saves(inp, x, w, Ep, chunk=65536):
    """zp [Ep, 9H] and sigmoid gate [Ep, 2H] in packed order (fp32 torch, TF32 off) -> FP16 ilv"""
    H = w.H
    r_rows = ilv_rows(inp["r"]) if inp["r"].dim() == 4 else inp["r"]
    zp = torch.empty(Ep, 9 * H, device=x.device, dtype=torch.float16)
    gs = torch.empty(Ep, 2 * H, device=x.device, dtype=torch.float16)
    for s in range(0, Ep, chunk):
        e = min(Ep, s + chunk)
        a0, a1, a2 = R.rotate_pack(x, inp["src"][s:e].long(), inp["tgt"][s:e].long(), inp["d"][s:e].view(-1, 9, 9),
                                   r_rows[s:e].float())
        h0 = a0 @ w.W0.T + w.b0
        n = e - s
        zp[s:e] = torch.cat((h0[:, 2 * H:].view(n, 3, H), (a1 @ w.W1.T).view(n, 4, H),
                             (a2 @ w.W2.T).view(n, 2, H)), 1).view(n, -1).half()
        gs[s:e] = torch.sigmoid(h0[:, : 2 * H]).half()
    return to_ilv(zp), to_ilv(gs)


def s1_torch(sz, sg, dinv, tgt, dOut, w, orig, E, chunk=65536):
    """fp32 stand-in for S1: dh [Ep, 1408] fp16 = [dgate 256 | dzp 1152], dDinv [E, 81] fp32 (orig order)"""
    H, C = w.H, w.C
    zp_all, sg_all = ilv_rows(sz), ilv_rows(sg)
    Ep = zp_all.shape[0]
    dev = dOut.device
    dh = torch.empty(Ep, 1408, device=dev, dtype=torch.float16)
    ddinv = torch.zeros(E, 81, device=dev)
    mperm, lfrom = list(R.M_PERM), list(R.L_FROM_M)
    gidx = torch.tensor(R.GATE_IDX, device=dev)
    for s in range(0, Ep, chunk):
        e = min(Ep, s + chunk)
        n = e - s
        zp, sgc = zp_all[s:e].float().view(n, 9, H), sg_all[s:e].float().view(n, 2, H)
        Di = dinv[s:e].view(n, 9, 9)
        d_out_e = dOut[tgt[s:e].long()]
        g = sgc[:, list(R.GATE_IDX)]
        z = torch.cat((torch.nn.functional.silu(zp[:, :1]), zp[:, 1:] * g), 1)
        vM = torch.cat(((z[:, 0:3].reshape(n, -1) @ w.V0.T + w.c0).view(n, 3, C),
                        (z[:, 3:7].reshape(n, -1) @ w.V1.T).view(n, 4, C),
                        (z[:, 7:9].reshape(n, -1) @ w.V2.T).view(n, 2, C)), 1)
        dDi = torch.bmm(d_out_e, vM[:, lfrom].transpose(1, 2))
        dvM = torch.bmm(Di.transpose(1, 2), d_out_e)[:, mperm]
        dz = torch.cat(((dvM[:, 0:3].reshape(n, -1) @ w.V0).view(n, 3, H),
                        (dvM[:, 3:7].reshape(n, -1) @ w.V1).view(n, 4, H),
                        (dvM[:, 7:9].reshape(n, -1) @ w.V2).view(n, 2, H)), 1)
        sgm = torch.sigmoid(zp[:, :1])
        dzp = torch.cat((dz[:, :1] * (sgm * (1 + zp[:, :1] * (1 - sgm))), dz[:, 1:] * g), 1)
        dsg = torch.zeros_like(sgc).index_add_(1, gidx, dz[:, 1:] * zp[:, 1:])
        dgate = (dsg * sgc * (1 - sgc)).reshape(n, -1)
        dh[s:e] = torch.cat((dgate, dzp.reshape(n, -1)), 1).half()
        o = orig[s:e].long()
        ok = o >= 0
        ddinv[o[ok]] = dDi.reshape(n, 81)[ok]
    return dh, ddinv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--s1", default="triton", choices=("torch", "triton", "cuda"))
    ap.add_argument("--be", type=int, default=8)
    ap.add_argument("--nw", type=int, default=4)
    ap.add_argument("--nst", type=int, default=2)
    ap.add_argument("--s3", type=int, default=2, help="1 = node_geo (dots), 2 = node_geo2 (CUDA cores)")
    ap.add_argument("--s23", action="store_true", help="S2+S3tgt fused (s23_tgt) + S3 src pass (node_geo_src)")
    ap.add_argument("--rad16", action="store_true", help="with --s23 / --s3 5: dradial FP16 packed (fold mode), compared after fp32 cast")
    ap.add_argument("--old", action="store_true", help="also time today's node_bwd on the same da")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=True, save=False)
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    x = L["x"].to(dev).float().contiguous()
    N = x.shape[0]
    torch.manual_seed(0)
    dOut = torch.randn(N, 9, w.C, device=dev)
    perm = inp["_perm"].to(dev)
    orig = perm.to(torch.int32).contiguous()
    valid = perm >= 0
    csr = build_csr(inp["src"], inp["tgt"], valid, N)
    sz, sg = forward_saves(inp, x, w, Ep)
    r_layout = 1 if inp["r"].dim() == 4 else 0
    W16 = [w.W0.half().contiguous(), w.W1.half().contiguous(), w.W2.half().contiguous()]
    da = [torch.empty(Ep, 768, device=dev, dtype=torch.float16), torch.empty(Ep, 1024, device=dev, dtype=torch.float16),
          torch.empty(Ep, 512, device=dev, dtype=torch.float16)]

    if args.s1 == "cuda":
        from dynamis_model.nnp.uma_fused.split_s1 import S1Weights
        from dynamis_model.nnp.uma_fused.split_s1_cu import s1_cu
        s1w = S1Weights(w, dev)

        def s1():
            return s1_cu(s1w, sz, sg, inp["dinv"], inp["tgt"], dOut, orig, E)
    elif args.s1 == "triton":
        from dynamis_model.nnp.uma_fused.split_s1 import S1Weights, s1_dz_dinv
        s1w = S1Weights(w, dev)

        def s1():
            return s1_dz_dinv(s1w, sz, sg, inp["dinv"], inp["slot"], inp["tile_nodes"], dOut, orig, E)
    else:
        def s1():
            return s1_torch(sz, sg, inp["dinv"], inp["tgt"], dOut, w, orig, E)

    def s2(dh):
        torch.mm(dh[:, :640], W16[0], out=da[0])
        torch.mm(dh[:, 640:1152], W16[1], out=da[1])
        torch.mm(dh[:, 1152:], W16[2], out=da[2])
        return da

    def s3(da):
        if args.s3 == 6:
            from dynamis_model.nnp.uma_fused.node_geo_cu2 import node_geo_cu2
            return node_geo_cu2(x, inp["d"], da, inp["r"], csr, orig, E, r_layout)
        if args.s3 == 5:
            from dynamis_model.nnp.uma_fused.node_geo_cu import node_geo_cu
            return node_geo_cu(x, inp["d"], da, inp["r"], csr, orig, E, r_layout)
        if args.s3 == 4:
            from dynamis_model.nnp.uma_fused.node_geo_cuda import node_geo_cuda
            return node_geo_cuda(x, inp["d"], da, inp["r"], csr, orig, E, r_layout)
        if args.s3 == 3:
            from dynamis_model.nnp.uma_fused.node_geo3 import node_geo3
            return node_geo3(x, inp["d"], da, inp["r"], csr, orig, E, r_layout, be=args.be, nw=args.nw)
        if args.s3 == 2:
            from dynamis_model.nnp.uma_fused.node_geo2 import node_geo2
            return node_geo2(x, inp["d"], da, inp["r"], csr, orig, E, r_layout, be=args.be, nw=args.nw)
        return node_geo(x, inp["d"], da, inp["r"], csr, orig, E, 2, r_layout, be=args.be, nw=args.nw, nst=args.nst)

    def s23(dh):
        from dynamis_model.nnp.uma_fused.s23_tgt import s23_tgt
        from dynamis_model.nnp.uma_fused.node_geo_src import node_geo_src
        dx, dD, drad, das = s23_tgt(W16, dh, x, inp["d"], inp["r"], inp["slot"], inp["tile_nodes"], orig, E,
                                    rad16=args.rad16)
        return node_geo_src(x, inp["d"], das, inp["r"], csr, orig, dx, dD, drad, rad16=args.rad16)

    def unpack16(drad):
        if not args.rad16:
            return drad
        out = torch.zeros(E, 1536, device=dev)
        ok = orig >= 0
        out[orig[ok].long()] = drad[ok].float()
        return out

    if args.rad16 and not args.s23:
        from dynamis_model.nnp.uma_fused.node_geo_cu import node_geo_cu as _ngc

        def s3(da):  # noqa: F811
            return _ngc(x, inp["d"], da, inp["r"], csr, orig, E, r_layout, rad16=True)

    def full():
        dh, ddinv = s1()
        dx, dD, drad = s23(dh) if args.s23 else s3(s2(dh))
        return dx, dD, ddinv, unpack16(drad)

    res = full()
    torch.cuda.synchronize()
    names = ("dx", "dD", "dDinv", "dradial")
    if not args.no_ref:
        g = torch.load(os.path.join(args.capture, "graph.pt"))
        ei = g["edge_index"].to(dev)
        D, Di, rad = g["wigner"].to(dev), g["wigner_inv_env"].to(dev), L["radial"].to(dev)
        if args.max_edges:
            n = args.max_edges
            ei, D, Di, rad = ei[:, :n], D[:n], Di[:n], rad[:n]
        ref = edge_block_backward_reference(x.double(), ei, D.double(), Di.double(), rad.double(),
                                            w.to(torch.float64), dOut.double())
        rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
        bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
        for lo, hi in ((0, 1), (1, 4), (4, 9)):
            bd[lo:hi, lo:hi] = True
        msg = []
        for nm, a, b in zip(names, res, ref):
            if nm in ("dD", "dDinv"):
                a, b = a.view(-1, 9, 9), b.view(-1, 9, 9)
                msg.append(f"{nm} {rel(a[:, bd], b[:, bd]):.2e} (off-blk max {a[:, ~bd].abs().max().item():.1e})")
            else:
                msg.append(f"{nm} {rel(a, b):.2e}")
        print("vs fp64: " + " | ".join(msg))
        del ref
    again = full()
    torch.cuda.synchronize()
    print("bitwise reproducible:", all(torch.equal(a, b) for a, b in zip(res, again)))
    dh, _ = s1()
    s2(dh)
    t1 = timeit(s1)
    t2 = timeit(lambda: s2(dh))
    t3 = timeit(lambda: s3(da)) if not args.s23 else timeit(lambda: s23(dh))
    tt = timeit(full)
    if args.s23:
        print(f"   s23 mode: 'S3' column = s23_tgt + node_geo_src (S2 column = cuBLAS for reference only)")
    if args.s1 in ("cuda", "triton"):
        from dynamis_model.nnp.uma_fused.split_s1 import s0_wt_lb as s0_wt
        print(f"   S0 (Wt + ct, inside S1) {timeit(lambda: s0_wt(s1w, dOut)):.3f} ms")
    print(f"E={E} Ep={Ep}: S1({args.s1}) {t1:.3f} | S2 cuBLAS {t2:.3f} | S3 node_geo {t3:.3f} | total {tt:.3f} ms")
    if args.old:
        from dynamis_model.nnp.uma_fused.node_bwd import node_bwd
        dai = torch.cat(da, 1).view(Ep // 128, 128, 144, 16).permute(0, 2, 1, 3).contiguous()
        rr = ilv_rows(inp["r"]).contiguous() if r_layout else inp["r"]
        sv = torch.zeros(Ep, 9 * w.C, device=dev, dtype=torch.float16)
        print(f"old node_bwd (incl. saved-v dDinv kernel) {timeit(lambda: node_bwd(x, inp['d'], dai, rr, csr, dOut, sv, orig=orig, num_out=E)):.3f} ms")


if __name__ == "__main__":
    main()
