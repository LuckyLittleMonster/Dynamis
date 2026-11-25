"""Direction B+C3 estimate: K1 as plain cuBLAS GEMMs on a precomputed A [Ep, 2304] (K0 output):
zp = A_m . W_m^T (+ b0), g = sigmoid(A0 . W0[:256]^T + b0[:256]); row-major outputs.

    python benchmarks/uma_fused/probe_k1_cublas.py --edges 580148
"""
import argparse, torch
ap = argparse.ArgumentParser(); ap.add_argument("--edges", type=int, default=580148); args = ap.parse_args()
Ep = (args.edges + 127) // 128 * 128
dev = "cuda"
A = torch.randn(Ep, 2304, device=dev, dtype=torch.float16)
W0 = torch.randn(640, 768, device=dev, dtype=torch.float16) * 0.03
W1 = torch.randn(512, 1024, device=dev, dtype=torch.float16) * 0.03
W2 = torch.randn(256, 512, device=dev, dtype=torch.float16) * 0.03
b0 = torch.randn(640, device=dev, dtype=torch.float16)
h0 = torch.empty(Ep, 640, device=dev, dtype=torch.float16)
zp = torch.empty(Ep, 9 * 128, device=dev, dtype=torch.float16)
def run(fuse_sigmoid=True):
    torch.addmm(b0, A[:, :768], W0.T, out=h0)
    torch.mm(A[:, 768:1792], W1.T, out=zp[:, 384:896])
    torch.mm(A[:, 1792:], W2.T, out=zp[:, 896:])
    if fuse_sigmoid:
        zp[:, :384].copy_(h0[:, 256:]); g = torch.sigmoid(h0[:, :256])
        return g
def t(fn, n=20):
    for _ in range(3): fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n
print(f"Ep={Ep}: K1 GEMMs only {t(lambda: run(False)):.3f} ms, + copy/sigmoid glue {t(run):.3f} ms")
