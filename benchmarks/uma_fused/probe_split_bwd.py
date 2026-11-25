"""Round 2: stand-in timings for a SPLIT backward (timing only, random operands, real 16k graph).

    R_ILV=1 python benchmarks/uma_fused/probe_split_bwd.py --capture $UMA_CAP16K
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import prepare  # noqa: E402

from dynamis_model.nnp.uma_fused.node_bwd import (  # noqa: E402
    _TABLES, _dinv_kernel, _node_bwd_kernel, build_csr, node_bwd_tables)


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
    args = ap.parse_args()
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, 0, no_ref=True, save=False)
    N = inp["x"].shape[0]
    C = H = 128
    print(f"E={E} Ep={Ep} N={N}")
    f16 = dict(device=dev, dtype=torch.float16)
    # ---- bandwidth references
    big = torch.empty(Ep * 2304, **f16)
    big2 = torch.empty_like(big)
    t = timeit(lambda: big2.copy_(big))
    print(f"copy {big.numel() * 2 / 1e9:.2f} GB -> {t:.3f} ms ({2 * big.numel() * 2 / t / 1e9:.2f} TB/s r+w)")
    f32w = torch.empty(Ep * 1536, device=dev)
    t = timeit(lambda: f32w.fill_(1.0))
    print(f"write fp32 dradial-size {f32w.numel() * 4 / 1e9:.2f} GB -> {t:.3f} ms ({f32w.numel() * 4 / t / 1e9:.2f} TB/s)")
    # ---- da GEMMs: dh [Ep, 1408] = [dgate 256 | dzp 1152] -> da_m [Ep, 2C * rows]
    dh = torch.randn(Ep, 1408, **f16)
    W0, W1, W2 = torch.randn(640, 768, **f16), torch.randn(512, 1024, **f16), torch.randn(256, 512, **f16)
    da = [torch.empty(Ep, 768, **f16), torch.empty(Ep, 1024, **f16), torch.empty(Ep, 512, **f16)]

    def da_gemm():
        torch.mm(dh[:, :640], W0, out=da[0])
        torch.mm(dh[:, 640:1152], W1, out=da[1])
        torch.mm(dh[:, 1152:], W2, out=da[2])
    t = timeit(da_gemm)
    fl = 2 * Ep * (640 * 768 + 512 * 1024 + 256 * 512)
    print(f"da GEMMs (cuBLAS fp16, strided A): {t:.3f} ms  {fl / t / 1e9:.0f} TFLOP/s")
    for i, (a, b) in enumerate(((dh[:, :640], W0), (dh[:, 640:1152], W1), (dh[:, 1152:], W2))):
        print(f"   m{i}: {timeit(lambda: torch.mm(a, b, out=da[i])):.3f} ms")
    # ---- dense dz stand-in: dv [Ep, 1152] . V_m -> dz [Ep, 1152]
    dv = torch.randn(Ep, 1152, **f16)
    V = [torch.randn(384, 384, **f16), torch.randn(512, 512, **f16), torch.randn(256, 256, **f16)]
    dz = torch.empty(Ep, 1152, **f16)

    def dz_gemm():
        torch.mm(dv[:, :384], V[0], out=dz[:, :384])
        torch.mm(dv[:, 384:896], V[1], out=dz[:, 384:896])
        torch.mm(dv[:, 896:], V[2], out=dz[:, 896:])
    print(f"dz dense GEMMs (strided out => copies): {timeit(dz_gemm):.3f} ms")
    dzs = [torch.empty(Ep, 384, **f16), torch.empty(Ep, 512, **f16), torch.empty(Ep, 256, **f16)]

    def dz_gemm2():
        torch.mm(dv[:, :384], V[0], out=dzs[0])
        torch.mm(dv[:, 384:896], V[1], out=dzs[1])
        torch.mm(dv[:, 896:], V[2], out=dzs[2])
    print(f"dz dense GEMMs (separate outs): {timeit(dz_gemm2):.3f} ms")
    # ---- Wt per node: dOut[:, l-block] . Vcat_l
    dO = torch.randn(N, 9, C, **f16)
    Vc = [torch.randn(C, 384, **f16), torch.randn(C, 1408, **f16), torch.randn(C, 1920, **f16)]
    Wt = [torch.empty(N, 1, 384, **f16), torch.empty(N, 3, 1408, **f16), torch.empty(N, 5, 1920, **f16)]

    def wt_gemm():
        torch.matmul(dO[:, 0:1], Vc[0], out=Wt[0])
        torch.matmul(dO[:, 1:4], Vc[1], out=Wt[1])
        torch.matmul(dO[:, 4:9], Vc[2], out=Wt[2])
    print(f"Wt per-node GEMMs: {timeit(wt_gemm):.3f} ms  ({sum(w.numel() for w in Wt) * 2 / 1e9:.2f} GB)")
    # ---- current node_bwd split
    node_bwd_tables(dev)
    rr_t, lb_t, lfm_t = _TABLES[dev]
    valid = inp["_perm"].to(dev) >= 0
    csr = build_csr(inp["src"], inp["tgt"], valid, N)
    orig = inp["_perm"].to(dev).to(torch.int32).contiguous()
    x = inp["x"].float().contiguous()
    da_ilv = torch.randn(Ep // 128, 144, 128, 16, **f16)
    r_rows = torch.randn(Ep, 1536, **f16)
    dx = torch.empty(N, 9, C, device=dev)
    drad = torch.empty(E, 1536, device=dev)
    ddp = torch.empty(E, 4, 81, device=dev)
    ddinv = torch.empty(E, 81, device=dev)
    sv = torch.randn(Ep, 9 * C, **f16)
    dOut = torch.randn(N, 9, C, device=dev)

    def nk():
        _node_bwd_kernel[(N, 2)](x, inp["d"], da_ilv, r_rows, rr_t, lb_t, orig, *csr, dx, drad, ddp,
                                 C=C, CB=64, NCB=2, PREC="tf32", NST=3, num_warps=1)

    def dk():
        _dinv_kernel[(N,)](dOut, sv, lfm_t, lb_t, orig, csr[2], csr[3], ddinv, C=C, PREC="tf32", NST=3, num_warps=1)
    print(f"node_bwd: _node_bwd_kernel {timeit(nk):.3f} ms | _dinv_kernel (saved v) {timeit(dk):.3f} ms | "
          f"ddp.sum {timeit(lambda: ddp.sum(1)):.3f} ms")


if __name__ == "__main__":
    main()
