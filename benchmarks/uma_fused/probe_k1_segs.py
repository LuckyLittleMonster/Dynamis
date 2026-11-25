"""Per-segment timing of the fused Triton K1 (k1_triton3) vs cuBLAS for the same GEMM (row-major out, no epilogue).
    python benchmarks/uma_fused/probe_k1_segs.py"""
import os, sys, torch, triton
sys.path.insert(0, os.path.dirname(__file__))
import k1_triton3 as K
triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
Ep = (580148 + 127) // 128 * 128
A = torch.randn(Ep, 2304, device="cuda", dtype=torch.float16)
W0 = torch.randn(640, 768, device="cuda") * 0.03; W1 = torch.randn(512, 1024, device="cuda") * 0.03
W2 = torch.randn(256, 512, device="cuda") * 0.03; b0 = torch.randn(640, device="cuda")
z = torch.empty(Ep * 1152, dtype=torch.float16, device="cuda"); g = torch.empty(Ep * 256, dtype=torch.float16, device="cuda")
k1 = K.K1(W0, W1, W2, b0)
def tm(fn, it=20):
    for _ in range(3): fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / it
allsegs = list(k1.segs); allwd = list(k1.wd)
for i, nm in enumerate(("gate", "s0", "m1", "m2")):
    k1.segs = [allsegs[i]]; k1.wd = [allwd[i]]
    ak0, nk, W, *_ = allsegs[i]
    o = torch.empty(Ep, W.shape[0], device="cuda", dtype=torch.float16)
    Wt = W.t().contiguous()
    print(f"{nm}: fused {tm(lambda: k1(A, z, g)):.3f} ms | cuBLAS same GEMM {tm(lambda: torch.mm(A[:, ak0:ak0 + nk], W.t(), out=o)):.3f} ms")
k1.segs = allsegs; k1.wd = allwd
print(f"all: {tm(lambda: k1(A, z, g)):.3f}")
