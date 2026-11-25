"""Correctness + timing of the CuTe conv1 -> gate -> conv2 chain (m=1 shapes).

    python benchmarks/uma_fused/test_cute_chain.py [--E 580224]
"""

import argparse
import time

import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from dynamis_model.nnp.uma_fused.cute_chain import chain_host


def cu(t):
    return from_dlpack(t, assumed_align=16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=580224)
    ap.add_argument("--K0", type=int, default=1024)
    ap.add_argument("--N0", type=int, default=512)
    ap.add_argument("--N1", type=int, default=512)
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    E, K0, N0, N1 = args.E, args.K0, args.N0, args.N1
    A = (torch.randn(E, K0, device=dev) * 0.5).half()
    W = (torch.randn(N0, K0, device=dev) / K0 ** 0.5).half()
    V = (torch.randn(N1, N0, device=dev) / N0 ** 0.5).half()
    G = torch.rand(E, N0, device=dev)
    out = torch.zeros(E, N1, device=dev)

    t0 = time.time()
    compiled = cute.compile(chain_host, cu(A), cu(W), cu(V), cu(G), cu(out))
    print(f"compile {time.time()-t0:.1f}s")
    compiled(cu(A), cu(W), cu(V), cu(G), cu(out))
    torch.cuda.synchronize()

    h = A.float() @ W.float().T
    z = (h * G).half().float()
    ref = z @ V.float().T
    rel = ((out - ref).norm() / ref.norm()).item()
    print(f"rel err vs torch (same fp16 rounding of z): {rel:.2e}")

    args_ = (cu(A), cu(W), cu(V), cu(G), cu(out))
    for _ in range(3):
        compiled(*args_)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    n = 20
    for _ in range(n):
        compiled(*args_)
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / n
    flop = 2 * E * K0 * N0 + 2 * E * N0 * N1
    print(f"cute chain: {ms:.3f} ms  {flop/ms/1e9:.0f} TFLOP/s")

    torch.backends.cuda.matmul.allow_tf32 = True
    Af, Wf, Vf = A.float(), W.float(), V.float()

    def torch_chain():
        return ((Af @ Wf.T) * G) @ Vf.T

    for _ in range(3):
        torch_chain()
    torch.cuda.synchronize()
    s.record()
    for _ in range(n):
        torch_chain()
    e.record()
    torch.cuda.synchronize()
    ms2 = s.elapsed_time(e) / n
    print(f"torch TF32 chain (2 cuBLAS GEMM + gate, unfused): {ms2:.3f} ms")


if __name__ == "__main__":
    main()
