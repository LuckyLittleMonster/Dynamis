"""K1 of the B4 forward (Triton, from benchmarks/uma_fused/k1_triton3.py): conv1 as persistent,
warp-specialised GEMMs (one launch per segment gate / s0 / m1 / m2) with a fused epilogue
(bias + sigmoid on the fp32 accumulator) storing straight into the contract ilv buffers:
save_g = sigmoid(gate) (Ep/128, 32, 128, 8) FP16, save_z = zp incl. bias (Ep/128, 144, 128, 8) FP16.

    k1 = K1(W0, W1, W2, b0)        # raw EdgeBlockWeights matrices
    k1(A, save_z, save_g)          # A = K0 output [Ep, 2304] FP16

Defaults BN 256, BK 64, 4 stages, 8 warps (env K1_* overrides kept for tuning).
"""
import os
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _seg_kernel(a_desc, w_desc, b_ptr, d_ptr, d_desc, NT, NPROG, cnt_ptr,
                AK0: tl.constexpr, NK: tl.constexpr, NBLK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                ND: tl.constexpr, DC0: tl.constexpr, NVAL: tl.constexpr, SIG: tl.constexpr, HAS_B: tl.constexpr,
                STAGES: tl.constexpr, WS: tl.constexpr, FL: tl.constexpr, STORE: tl.constexpr, BLOCKED: tl.constexpr = 0, SEV: tl.constexpr = "",
                DYN: tl.constexpr = False):
    pid = tl.program_id(0)
    if DYN:   # capacity buffers: real tile count in device memory
        NT = tl.minimum(tl.load(cnt_ptr), NT)
    ntiles = NT * NBLK
    NG: tl.constexpr = BN // 8
    if BLOCKED:   # contiguous job block per program (same counts as round-robin)
        q = ntiles // NPROG
        r = ntiles - q * NPROG
        j0 = pid * q + tl.minimum(pid, r)
        j1 = j0 + q + (pid < r).to(tl.int32)
        jstep = 1
    else:
        j0 = pid
        j1 = ntiles
        jstep = NPROG
    for job in tl.range(j0, j1, jstep, flatten=FL, warp_specialize=WS):
        t = job // NBLK
        nb = job % NBLK
        acc = tl.zeros((128, BN), dtype=tl.float32)
        for k in range(0, NK, BK):
            a = a_desc.load([t * 128, AK0 + k])
            w = w_desc.load([nb * BN, k])
            acc = tl.dot(a, w.T, acc)
        if HAS_B:
            acc = acc + tl.load(b_ptr + nb * BN + tl.arange(0, BN))[None, :]
        if SIG:
            acc = tl.sigmoid(acc)
        v3 = tl.permute(tl.reshape(acc.to(tl.float16), (128, NG, 8)), (1, 0, 2))
        if STORE == 1:
            d_desc.store([t * (ND // 8) + (DC0 + nb * BN) // 8, 0, 0], v3)
        else:
            gi = tl.arange(0, NG)[:, None, None]
            off = gi * 1024 + tl.arange(0, 128)[None, :, None] * 8 + tl.arange(0, 8)[None, None, :]
            base = d_ptr + t * (128 * ND) + (DC0 + nb * BN) * 128
            if NVAL < NBLK * BN:
                tl.store(base + off, v3, mask=(nb * BN + gi * 8) < NVAL, eviction_policy=SEV)
            else:
                tl.store(base + off, v3, eviction_policy=SEV)


class K1:
    def __init__(self, W0, W1, W2, b0):
        e = os.environ.get
        self.BN = int(e("K1_BN", "256")); self.BK = int(e("K1_BK", "64")); self.ST = int(e("K1_ST", "4"))
        self.nw = int(e("K1_NW", "8")); self.WS = int(e("K1_WS", "1")); self.FL = int(e("K1_FL", "1"))
        self.STORE = int(e("K1_STORE", "0"))
        self.nprog = int(e("K1_NPROG", torch.cuda.get_device_properties(0).multi_processor_count))
        BN = self.BN
        h = lambda W: W.half().contiguous()
        def padn(W, n):
            if W.shape[0] % n == 0: return h(W)
            o = torch.zeros((W.shape[0] + n - 1) // n * n, W.shape[1], device=W.device); o[:W.shape[0]] = W.float(); return h(o)
        def padb(b, n):
            o = torch.zeros((b.shape[0] + n - 1) // n * n, device=b.device); o[:b.shape[0]] = b.float(); return o
        BNs = int(e("K1_BN_S0", str(BN)))
        # (AK0, NK, W, bias, ND, DC0, NVAL, SIG, BN, dst)
        self.segs = [
            (0, 768, padn(W0[:256], BN), padb(b0[:256], BN), 256, 0, 256, 1, BN, "g"),
            (0, 768, padn(W0[256:], BNs), padb(b0[256:], BNs), 1152, 0, 384, 0, BNs, "z"),
            (768, 1024, padn(W1, BN), None, 1152, 384, 512, 0, BN, "z"),
            (1792, 512, padn(W2, BN), None, 1152, 896, 256, 0, BN, "z"),
        ]
        self.wd = [TensorDescriptor.from_tensor(s[2], [s[8], self.BK]) for s in self.segs]
        from triton.runtime import _allocation
        if isinstance(_allocation._allocator.get(), _allocation.NullAllocator):   # TMA descriptors need scratch
            triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))

    def __call__(self, A, save_z, save_g, cnt=None):
        # descriptors are built per call and NOT cached: a TensorDescriptor holds a reference to its tensor,
        # so a cache keeps every call's A (2.9 GB at 16k) and zp / g buffers alive (OOM in e2e, 06:24)
        dd = {}
        for nm, buf in (("z", save_z), ("g", save_g)):
            v = buf.view(-1, 128, 8)
            dd[nm] = {bn: TensorDescriptor.from_tensor(v, [bn // 8, 128, 8]) for bn in (128, 256)}
        ad = TensorDescriptor.from_tensor(A, [128, self.BK])
        nt = A.shape[0] // 128
        for (ak0, nk, W, b, nd, dc0, nval, sig, bn, dst), wd in zip(self.segs, self.wd):
            nblk = W.shape[0] // bn
            dptr = save_g if dst == "g" else save_z
            _seg_kernel[(min(self.nprog, nt * nblk),)](
                ad, wd, b if b is not None else W, dptr, dd[dst][bn], nt, self.nprog, cnt if cnt is not None else W,
                AK0=ak0, NK=nk, NBLK=nblk, BN=bn, BK=self.BK, ND=nd, DC0=dc0, NVAL=nval, SIG=sig,
                HAS_B=b is not None, STAGES=self.ST, WS=bool(self.WS), FL=bool(self.FL), STORE=self.STORE, BLOCKED=int(os.environ.get("K1_BLOCKED", "0")), SEV=os.environ.get("K1_SEV", ""), DYN=cnt is not None,
                num_warps=self.nw, num_stages=self.ST)
