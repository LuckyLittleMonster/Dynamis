"""K1 of the B+C3 forward as ONE fused GEMM kernel (Triton, tcgen05), v2: generic BN via a job table.
  A [Ep, 2304] FP16 (K0 output, M-row order) ->
  save_z = zp [Ep, 1152] (+bias for s0), save_g = sigmoid(gate + b) [Ep, 256], FP16, written directly in
  the contract-v2 interleave (Ep/128, ncols/8, 128, 8) from the fp32 accumulator.

Job = one 128-edge tile x one BN-column block. Table row: (A k0, nk, W row, is_gate, dst col, valid groups of 8).
BN=128: 11 jobs / tile. BN=256: 6 jobs / tile (s0 tail block padded with 128 zero weight rows, masked store).

    python benchmarks/uma_fused/k1_triton2.py     # self-test + timing sweep on random data (16k size)
"""
import os
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


def build(W0, W1, W2, b0, BN):
    """Returns (Wcat [njobs*BN, 1024] fp16, bcat [njobs*BN] fp32, table [njobs, 8] int32)."""
    dev = W0.device
    segs = []  # (ak0, nk, W rows tensor [nrows, nk], bias rows, is_gate, dst col)
    W0 = W0.float(); W1 = W1.float(); W2 = W2.float(); b0 = b0.float()
    if BN == 128:
        for j in range(2): segs.append((0, 768, W0[j * 128:(j + 1) * 128], b0[j * 128:(j + 1) * 128], 1, j * 128))
        for j in range(3): segs.append((0, 768, W0[256 + j * 128:256 + (j + 1) * 128], b0[256 + j * 128:256 + (j + 1) * 128], 0, j * 128))
        for j in range(4): segs.append((768, 1024, W1[j * 128:(j + 1) * 128], None, 0, 384 + j * 128))
        for j in range(2): segs.append((1792, 512, W2[j * 128:(j + 1) * 128], None, 0, 896 + j * 128))
    else:
        assert BN == 256
        segs.append((0, 768, W0[0:256], b0[0:256], 1, 0))
        segs.append((0, 768, W0[256:512], b0[256:512], 0, 0))
        segs.append((0, 768, W0[512:640], b0[512:640], 0, 256))   # 128 valid cols
        for j in range(2): segs.append((768, 1024, W1[j * 256:(j + 1) * 256], None, 0, 384 + j * 256))
        segs.append((1792, 512, W2, None, 0, 896))
    nj = len(segs)
    Wcat = torch.zeros(nj * BN, 1024, dtype=torch.float16, device=dev)
    bcat = torch.zeros(nj * BN, dtype=torch.float32, device=dev)
    tab = torch.zeros(nj, 8, dtype=torch.int32)
    for j, (ak0, nk, Wr, br, isg, dc) in enumerate(segs):
        Wcat[j * BN:j * BN + Wr.shape[0], :nk] = Wr.half()
        if br is not None:
            bcat[j * BN:j * BN + br.shape[0]] = br
        tab[j] = torch.tensor([ak0, nk, j * BN, isg, dc, Wr.shape[0] // 8, 0, 0])
    return Wcat.contiguous(), bcat, tab.to(dev).contiguous()


@triton.jit
def _k1_kernel(a_desc, w_desc, b_ptr, tab_ptr, z_ptr, g_ptr, NT, NJ: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr, STAGES: tl.constexpr, WS: tl.constexpr):
    job = tl.program_id(0)
    t = job // NJ
    j = job % NJ
    ak0 = tl.load(tab_ptr + j * 8 + 0)
    nk = tl.load(tab_ptr + j * 8 + 1)
    wrow = tl.load(tab_ptr + j * 8 + 2)
    isg = tl.load(tab_ptr + j * 8 + 3)
    dc = tl.load(tab_ptr + j * 8 + 4)
    nvg = tl.load(tab_ptr + j * 8 + 5)
    acc = tl.zeros((128, BN), dtype=tl.float32)
    for k in tl.range(0, nk, BK, num_stages=STAGES, warp_specialize=WS):
        a = a_desc.load([t * 128, ak0 + k])
        w = w_desc.load([wrow, k])
        acc = tl.dot(a, w.T, acc)
    cols = tl.arange(0, BN)
    acc = acc + tl.load(b_ptr + wrow + cols)[None, :]
    NG: tl.constexpr = BN // 8
    gi = tl.arange(0, NG)[:, None, None]
    OFF3 = gi * 1024 + tl.arange(0, 128)[None, :, None] * 8 + tl.arange(0, 8)[None, None, :]
    msk = gi < nvg
    if isg != 0:
        v3 = tl.permute(tl.reshape(tl.sigmoid(acc).to(tl.float16), (128, NG, 8)), (1, 0, 2))
        tl.store(g_ptr + t * (128 * 256) + dc * 128 + OFF3, v3, mask=msk)
    else:
        v3 = tl.permute(tl.reshape(acc.to(tl.float16), (128, NG, 8)), (1, 0, 2))
        tl.store(z_ptr + t * (128 * 1152) + dc * 128 + OFF3, v3, mask=msk)


class K1:
    def __init__(self, W0, W1, W2, b0, BN=None, BK=None, STAGES=None, num_warps=None, WS=None):
        e = os.environ.get
        self.BN = BN or int(e("K1_BN", "256"))
        self.BK = BK or int(e("K1_BK", "64"))
        self.ST = STAGES or int(e("K1_ST", "3"))
        self.nw = num_warps or int(e("K1_NW", "4"))
        self.WS = int(e("K1_WS", "0")) if WS is None else WS
        self.Wcat, self.bcat, self.tab = build(W0, W1, W2, b0, self.BN)
        self.nj = self.tab.shape[0]
        self.wd = TensorDescriptor.from_tensor(self.Wcat, [self.BN, self.BK])
        self._ad = {}

    def __call__(self, A, save_z, save_g):
        key = A.data_ptr()
        if key not in self._ad:
            self._ad[key] = TensorDescriptor.from_tensor(A, [128, self.BK])
        nt = A.shape[0] // 128
        _k1_kernel[(nt * self.nj,)](self._ad[key], self.wd, self.bcat, self.tab, save_z, save_g, nt, NJ=self.nj,
                                    BN=self.BN, BK=self.BK, STAGES=self.ST, WS=bool(self.WS), num_warps=self.nw)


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

    cfgs = [(256, 64, 3, 4, 0), (256, 64, 3, 8, 0), (256, 64, 4, 8, 0), (256, 64, 3, 4, 1), (256, 64, 3, 8, 1),
            (256, 128, 2, 8, 0), (128, 64, 3, 4, 1), (128, 64, 4, 4, 1)]
    if os.environ.get("K1_CFGS"):
        cfgs = [tuple(int(v) for v in c.split(",")) for c in os.environ["K1_CFGS"].split(";")]
    for BN, BK, ST, NW, WS in cfgs:
        try:
            k1 = K1(W0, W1, W2, b0, BN=BN, BK=BK, STAGES=ST, num_warps=NW, WS=WS)
            fn = lambda: k1(A, z, g)
            z.zero_(); g.zero_()
            fn(); torch.cuda.synchronize()
            zg = ilv_rows(z, 1152)[:n].float(); gg = ilv_rows(g, 256)[:n].float()
            ez = ((zg - zr).norm() / zr.norm()).item(); eg = ((gg - gr).norm() / gr.norm()).item()
            print(f"BN={BN} BK={BK} ST={ST} nw={NW} ws={WS}: {tm(fn):.3f} ms  err z {ez:.2e} g {eg:.2e}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"BN={BN} BK={BK} ST={ST} nw={NW} ws={WS}: FAILED {type(ex).__name__}: {str(ex)[:300]}", flush=True)
