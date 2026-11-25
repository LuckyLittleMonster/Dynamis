"""K1 of the B+C3 forward, v6 (= v3 with A loaded by pointer loads + L2 eviction hint K1_AEV (evict_first) instead of TMA). v3: persistent, warp-specialised Triton GEMMs (one launch per conv1 segment,
static K), fused epilogue bias + sigmoid + direct contract-v2 ilv store (Ep/128, ncols/8, 128, 8).
Segments: gate (A[:, :768] x W0[:256], sigmoid -> save_g), s0 (A[:, :768] x W0[256:], +b -> save_z[:, :384]),
m1 (A[:, 768:1792] x W1 -> save_z[:, 384:896]), m2 (A[:, 1792:] x W2 -> save_z[:, 896:]).

    python benchmarks/uma_fused/k1_triton3.py      # self-test + timing sweep (random data, 16k size)
env: K1_BN (256), K1_BK (64), K1_ST (4), K1_NW (8), K1_WS (1), K1_FL (1), K1_STORE (0 ptr-permute, 1 TMA 3D)
"""
import os
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _seg_kernel(a_ptr, w_desc, b_ptr, d_ptr, d_desc, NT, NPROG,
                AK0: tl.constexpr, NK: tl.constexpr, NBLK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                ND: tl.constexpr, DC0: tl.constexpr, NVAL: tl.constexpr, SIG: tl.constexpr, HAS_B: tl.constexpr,
                STAGES: tl.constexpr, WS: tl.constexpr, FL: tl.constexpr, STORE: tl.constexpr, BLOCKED: tl.constexpr = 0, SEV: tl.constexpr = "", AEV: tl.constexpr = ""):
    pid = tl.program_id(0)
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
            a = tl.load(a_ptr + (t * 128 + tl.arange(0, 128))[:, None] * 2304 + AK0 + k + tl.arange(0, BK)[None, :], eviction_policy=AEV)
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
        self._ad = {}

    def __call__(self, A, save_z, save_g):
        key = (A.data_ptr(), save_z.data_ptr(), save_g.data_ptr())
        if key not in self._ad:
            dd = {}
            for nm, buf, nd in (("z", save_z, 1152), ("g", save_g, 256)):
                v = buf.view(-1, 128, 8)
                dd[nm] = {bn: TensorDescriptor.from_tensor(v, [bn // 8, 128, 8]) for bn in (128, 256)}
            self._ad[key] = (TensorDescriptor.from_tensor(A, [128, self.BK]), dd)
        ad, dd = self._ad[key]
        nt = A.shape[0] // 128
        for (ak0, nk, W, b, nd, dc0, nval, sig, bn, dst), wd in zip(self.segs, self.wd):
            nblk = W.shape[0] // bn
            dptr = save_g if dst == "g" else save_z
            _seg_kernel[(min(self.nprog, nt * nblk),)](
                A, wd, b if b is not None else W, dptr, dd[dst][bn], nt, self.nprog,
                AK0=ak0, NK=nk, NBLK=nblk, BN=bn, BK=self.BK, ND=nd, DC0=dc0, NVAL=nval, SIG=sig,
                HAS_B=b is not None, STAGES=self.ST, WS=bool(self.WS), FL=bool(self.FL), STORE=self.STORE, BLOCKED=int(os.environ.get("K1_BLOCKED", "0")), SEV=os.environ.get("K1_SEV", ""), AEV=os.environ.get("K1_AEV", "evict_first"),
                num_warps=self.nw, num_stages=self.ST)


def ilv_rows(t, ncols):
    nt = t.numel() // (128 * ncols)
    return t.reshape(nt, ncols // 8, 128, 8).permute(0, 2, 1, 3).reshape(nt * 128, ncols)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", type=int, default=580148)
    args = ap.parse_args()
    Ep = (args.edges + 127) // 128 * 128
    dev = "cuda"
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
    torch.manual_seed(0)
    A = torch.randn(Ep, 2304, device=dev, dtype=torch.float16)
    W0 = torch.randn(640, 768, device=dev) * 0.03
    W1 = torch.randn(512, 1024, device=dev) * 0.03
    W2 = torch.randn(256, 512, device=dev) * 0.03
    b0 = torch.randn(640, device=dev)
    z = torch.empty(Ep * 1152, dtype=torch.float16, device=dev)
    g = torch.empty(Ep * 256, dtype=torch.float16, device=dev)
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

    k1 = K1(W0, W1, W2, b0)
    fn = lambda: k1(A, z, g)
    z.zero_(); g.zero_()
    fn(); torch.cuda.synchronize()
    zg = ilv_rows(z, 1152)[:n].float(); gg = ilv_rows(g, 256)[:n].float()
    ez = ((zg - zr).norm() / zr.norm()).item(); eg = ((gg - gr).norm() / gr.norm()).item()
    cfg = {k: os.environ.get(k) for k in ("K1_BN", "K1_BK", "K1_ST", "K1_NW", "K1_WS", "K1_FL", "K1_STORE", "K1_BN_S0") if os.environ.get(k)}
    print(f"{cfg}: {tm(fn):.3f} ms  err z {ez:.2e} g {eg:.2e}", flush=True)
