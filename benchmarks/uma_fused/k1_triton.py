"""K1 of the B+C3 forward as ONE fused GEMM kernel (Triton, tcgen05 via tl.dot):
  A [Ep, 2304] FP16 (K0 output, M-row order) ->
  save_z = conv1 pre-activations zp [Ep, 1152] (+bias for s0), save_g = sigmoid(gate + b) [Ep, 256],
  both FP16, written directly in the contract-v2 tile-blocked interleave (Ep/128, ncols/8, 128, 8)
  from the fp32 accumulator (bias + sigmoid in fp32; one FP16 rounding).

One program = one 128-edge tile x one 128-column output block; 11 blocks:
  0-1 gate (K = A[:, 0:768], W0[0:256]), 2-4 s0 (A[:, 0:768], W0[256:640]),
  5-8 m1 (A[:, 768:1792], W1), 9-10 m2 (A[:, 1792:2304], W2).
Weights are packed into Wcat [1408, 1024] (block j = rows of its W, K zero padded).

    python benchmarks/uma_fused/k1_triton.py          # self-test + timing on random data (16k size)
"""
import os
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

NBLK = 11


def pack_weights(W0, W1, W2, b0):
    """W0 [640, 768], W1 [512, 1024], W2 [256, 512] (out x in, as in the captured layer), b0 [640]."""
    dev = W0.device
    Wcat = torch.zeros(NBLK * 128, 1024, dtype=torch.float16, device=dev)
    Wcat[0:640, :768] = W0.half()
    Wcat[640:1152, :1024] = W1.half()
    Wcat[1152:1408, :512] = W2.half()
    bcat = torch.zeros(NBLK * 128, dtype=torch.float32, device=dev)
    bcat[0:640] = b0.float()
    return Wcat.contiguous(), bcat


@triton.jit
def _k1_kernel(a_desc, w_desc, b_ptr, z_ptr, g_ptr, NT, BK: tl.constexpr, STAGES: tl.constexpr,
               ILV_TMA: tl.constexpr, PERSIST: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    total = NT * 11
    if PERSIST:
        start = pid
        step = NPROG
    else:
        start = pid
        step = total
    for job in range(start, total, step):
        t = job // 11
        n = job % 11
        if n < 5:
            ak0 = 0
            nk = 768
        elif n < 9:
            ak0 = 768
            nk = 1024
        else:
            ak0 = 1792
            nk = 512
        acc = tl.zeros((128, 128), dtype=tl.float32)
        for k in tl.range(0, nk, BK, num_stages=STAGES):
            a = a_desc.load([t * 128, ak0 + k])
            w = w_desc.load([n * 128, k])
            acc = tl.dot(a, w.T, acc)
        cols = tl.arange(0, 128)
        rows = tl.arange(0, 128)
        OFF3 = tl.arange(0, 16)[:, None, None] * 1024 + tl.arange(0, 128)[None, :, None] * 8 + tl.arange(0, 8)[None, None, :]
        acc = acc + tl.load(b_ptr + n * 128 + cols)[None, :]
        # ilv: (t, c // 8, e, c % 8); a 128-col block = 16 groups of (128 x 8) = one contiguous 32 KB chunk
        if ILV_TMA == 0:
            off = (cols[None, :] // 8) * 1024 + rows[:, None] * 8 + (cols[None, :] % 8)
        elif ILV_TMA == 1:   # timing probe only: row-major inside the chunk (wrong layout)
            off = rows[:, None] * 128 + cols[None, :]
        if n < 2:
            v = tl.sigmoid(acc).to(tl.float16)
            gb = g_ptr + t * (128 * 256) + n * (128 * 128)
            if ILV_TMA == 2:
                v3 = tl.permute(tl.reshape(v, (128, 16, 8)), (1, 0, 2))
                tl.store(gb + OFF3, v3)
            else:
                tl.store(gb + off, v)
        else:
            if n < 5:
                dc = (n - 2) * 128
            elif n < 9:
                dc = 384 + (n - 5) * 128
            else:
                dc = 896 + (n - 9) * 128
            zb = z_ptr + t * (128 * 1152) + dc * 128
            if ILV_TMA == 2:
                v3 = tl.permute(tl.reshape(acc.to(tl.float16), (128, 16, 8)), (1, 0, 2))
                tl.store(zb + OFF3, v3)
            else:
                tl.store(zb + off, acc.to(tl.float16))


_DESC = {}


def k1_fused(A, Wcat, bcat, save_z, save_g, BK=64, STAGES=4, num_warps=8, persist=None, nprog=None):
    Ep = A.shape[0]
    nt = Ep // 128
    key = (A.data_ptr(), Wcat.data_ptr(), BK)
    if key not in _DESC:
        _DESC[key] = (TensorDescriptor.from_tensor(A, [128, BK]), TensorDescriptor.from_tensor(Wcat, [128, BK]))
    ad, wd = _DESC[key]
    if persist is None:
        persist = int(os.environ.get("K1_PERSIST", "0"))
    if persist:
        nprog = nprog or int(os.environ.get("K1_NPROG", torch.cuda.get_device_properties(0).multi_processor_count))
        grid = (nprog,)
    else:
        nprog = 1
        grid = (nt * 11,)
    _k1_kernel[grid](ad, wd, bcat, save_z, save_g, nt, BK=BK, STAGES=STAGES, ILV_TMA=int(os.environ.get("K1_STORE", "2")),
                     PERSIST=persist, NPROG=nprog, num_warps=num_warps)


def ilv_rows(t, ncols):
    nt = t.numel() // (128 * ncols)
    return t.view(nt, ncols // 8, 128, 8).permute(0, 2, 1, 3).reshape(nt * 128, ncols)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", type=int, default=580148)
    args = ap.parse_args()
    Ep = (args.edges + 127) // 128 * 128
    dev = "cuda"
    torch.manual_seed(0)
    A = torch.randn(Ep, 2304, device=dev, dtype=torch.float16)
    W0 = torch.randn(640, 768, device=dev) * 0.03
    W1 = torch.randn(512, 1024, device=dev) * 0.03
    W2 = torch.randn(256, 512, device=dev) * 0.03
    b0 = torch.randn(640, device=dev)
    Wcat, bcat = pack_weights(W0, W1, W2, b0)
    z = torch.empty(Ep * 1152, dtype=torch.float16, device=dev)
    g = torch.empty(Ep * 256, dtype=torch.float16, device=dev)
    # reference (fp32 on the FP16-rounded operands)
    n = 8192
    Af = A[:n].float()
    h0 = Af[:, :768] @ W0.half().float().t() + b0
    zr = torch.cat((h0[:, 256:], Af[:, 768:1792] @ W1.half().float().t(), Af[:, 1792:] @ W2.half().float().t()), 1)
    gr = torch.sigmoid(h0[:, :256])

    def tm(fn, it=20):
        for _ in range(3): fn()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(it): fn()
        e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / it

    cfgs = [(64, 3, 4, 0), (64, 4, 4, 0), (64, 3, 8, 0), (64, 4, 8, 0), (128, 2, 8, 0), (128, 3, 8, 0),
            (64, 4, 4, 1), (64, 3, 8, 1), (128, 2, 8, 1)]
    if os.environ.get("K1_CFG"):
        cfgs = [tuple(int(v) for v in os.environ["K1_CFG"].split(","))]
    for BK, ST, NW, P in cfgs:
        try:
            fn = lambda: k1_fused(A, Wcat, bcat, z, g, BK=BK, STAGES=ST, num_warps=NW, persist=P)
            fn(); torch.cuda.synchronize()
            zg = ilv_rows(z, 1152)[:n].float(); gg = ilv_rows(g, 256)[:n].float()
            ez = ((zg - zr).norm() / zr.norm()).item(); eg = ((gg - gr).norm() / gr.norm()).item()
            print(f"BK={BK} ST={ST} nw={NW} persist={P}: {tm(fn):.3f} ms  err z {ez:.2e} g {eg:.2e}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"BK={BK} ST={ST} nw={NW} persist={P}: FAILED {type(ex).__name__}: {str(ex)[:200]}", flush=True)
