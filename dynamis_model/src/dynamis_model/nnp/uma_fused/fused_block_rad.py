"""Fused UMA-s edge block with the radial MLP's LAST Linear (fc3: 128 -> 1536) folded in (NOTES_RAD.md).

    blk = FusedEdgeBlockRad(EdgeBlockWeights.from_edgewise(edgewise), W_last [1536,128], b_last [1536])
    out = blk.apply(x, edge_index, wigner, wigner_inv_env, h)   # h = radial MLP's last hidden [E, 128]
    out = blk.op(x, edge_index, wigner, wigner_inv_env, h)      # same custom op dynamis::uma_edge_block: the
                                                                # "radial" slot carries h, its grad is dh [E, 128]
Forward (RAD_FWD=gemm, default): rad_gemm (Triton gather-GEMM: h[pc] FP16 x W_last^T FP16, fp32 acc, + b) writes
the FP16 packed radial [Ep,1536] directly (no [E,1536] fp32 radial, no cast / gather pass) -> unchanged K0 / K1 / K2t;
the FP16 radial is kept for S3 (RAD_SAVE_R=1) or recomputed in the backward (0).
RAD_FWD=k0r: K0r (k0_rad.k0r) computes the radial chunks with tl.dot inside K0 (never written) — slower so far.
Backward: S0 / S1 / S2 as _bwd_split; S3 = node_geo_cu_rad (dradial FP16 PACKED [Ep,1536], no fp32 write);
dh = dradial . W_last by dh_gemm (Triton tl.dot, FP16 in / fp32 acc, deterministic) writing dh [E,128] fp32
straight into the original edge order. Weights (incl. W_last / b_last) frozen. Eager / autograd path only
(no CUDA-graph / cap mode yet).
"""
import os

import torch
import triton
import triton.language as tl

from dynamis_model.nnp.uma_fused.fused_block_v3 import (FusedEdgeBlockV3, _GEO_CACHE, GEO_STATS, K0_BE, K0_NW,
                                                         _k2, _tile_count)
from dynamis_model.nnp.uma_fused.fused_block import _ilv_alloc
from dynamis_model.nnp.uma_fused.k0_rad import k0r
from dynamis_model.nnp.uma_fused.k0_rotate import k0

K0R_BE = int(os.environ.get("K0R_BE", "32"))
K0R_NW = int(os.environ.get("K0R_NW", "4"))
SAVE_R = int(os.environ.get("RAD_SAVE_R", "1"))     # 1: keep the FP16 packed radial for S3; 0: recompute in bwd
RAD_SPLIT = os.environ.get("RAD_SPLIT", "0") == "1"   # 3-pass FP16 split radial GEMM (precision option)
RAD_FWD = os.environ.get("RAD_FWD", "gemm" if RAD_SPLIT else "k0rc")   # k0rc (default, NOTES_K0R.md): CuTe K0r |
                                                   # gemm: rad_gemm + K0 | k0r: fused K0r (Triton)
                                                   # | k0rc: fused K0r, CuTe tcgen05 (k0r_cute.py, NOTES_K0R.md)


@triton.jit
def _dh_gemm(dr_ptr, w_ptr, perm_ptr, out_ptr, BM: tl.constexpr, BK: tl.constexpr):
    """out[perm[p], :] = dr[p, :] @ W  (dr FP16 [Ep,1536] packed, W FP16 [1536,128]); rows with perm < 0 skipped"""
    pid = tl.program_id(0)
    rows = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    n = tl.arange(0, 128)
    acc = tl.zeros([BM, 128], dtype=tl.float32)
    for k0 in range(0, 1536, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(dr_ptr + rows[:, None] * 1536 + k[None, :])
        b = tl.load(w_ptr + k[:, None] * 128 + n[None, :])
        acc = tl.dot(a, b, acc)
    p = tl.load(perm_ptr + rows).to(tl.int64)
    tl.store(out_ptr + p[:, None] * 128 + n[None, :], acc, mask=(p >= 0)[:, None])


def dh_gemm(drad16, wl16, perm, E, BM=64, BK=64, nw=4):
    Ep = drad16.shape[0]
    assert Ep % BM == 0 and drad16.is_contiguous() and wl16.is_contiguous()
    out = torch.empty(E, 128, device=drad16.device, dtype=torch.float32)
    _dh_gemm[(Ep // BM,)](drad16, wl16, perm, out, BM=BM, BK=BK, num_warps=nw)
    return out


@triton.jit
def _rad_gemm(h_ptr, pc_ptr, wt_ptr, b_ptr, r_ptr, BM: tl.constexpr, BN: tl.constexpr, cnt_ptr=None,
              DYN: tl.constexpr = False, wlo_ptr=None, SPLIT: tl.constexpr = False):
    """r[p, :] = FP16(h[pc[p]] @ W_last^T + b_last)   (packed row-major [Ep, 1536]; h gathered + cast in registers)"""
    pid = tl.program_id(0)
    if DYN:
        if pid * BM >= tl.load(cnt_ptr) * 128:
            return
    rows = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    k = tl.arange(0, 128)
    pe = tl.load(pc_ptr + rows).to(tl.int64)
    hf = tl.load(h_ptr + pe[:, None] * 128 + k[None, :]).to(tl.float32)
    a = hf.to(tl.float16)
    if SPLIT:   # 3-pass FP16 split (h = hi + lo, W = hi + lo): ~fp32-accurate radial (only the final FP16 store rounds)
        a_lo = (hf - a.to(tl.float32)).to(tl.float16)
    for n0 in tl.static_range(0, 1536, BN):
        n = n0 + tl.arange(0, BN)
        w = tl.load(wt_ptr + k[:, None] * 1536 + n[None, :])
        acc = tl.dot(a, w)
        if SPLIT:
            acc = tl.dot(a_lo, w, acc)
            acc = tl.dot(a, tl.load(wlo_ptr + k[:, None] * 1536 + n[None, :]), acc)
        acc = acc + tl.load(b_ptr + n)[None, :]
        tl.store(r_ptr + rows[:, None] * 1536 + n[None, :], acc.to(tl.float16))


RG_BM = int(os.environ.get("RG_BM", "128"))
RG_BN = int(os.environ.get("RG_BN", "64"))
RG_NW = int(os.environ.get("RG_NW", "8"))


def rad_gemm(h, pc, wt16, bl, out, cnt=None, BM=None, BN=None, nw=None, wt_lo=None):
    """wt_lo (FP16 residual of W_last^T) -> 3-pass split GEMM (RAD_SPLIT=1)"""
    BM, BN, nw = BM or RG_BM, BN or RG_BN, nw or RG_NW
    Ep = out.shape[0]
    assert Ep % BM == 0 and h.is_contiguous() and out.is_contiguous()
    kw = dict(cnt_ptr=cnt, DYN=True) if cnt is not None else {}
    if wt_lo is not None:
        kw.update(wlo_ptr=wt_lo, SPLIT=True)
    _rad_gemm[(Ep // BM,)](h, pc, wt16, bl, out, BM=BM, BN=BN, num_warps=nw, **kw)
    return out


class FusedEdgeBlockRad(FusedEdgeBlockV3):
    def __init__(self, w, W_last, b_last, device="cuda", cuda_graph=False):
        """cuda_graph: False (eager) or "cap" (capacity mode of FusedEdgeBlockV3 through its radial_fill / s3_rad
        hooks: rad_gemm fills the static FP16 radial buffer, S3 variant + dh GEMM inside the captured backward)"""
        assert cuda_graph in (False, "cap"), "radial fold: eager or cap mode"
        super().__init__(w, device, cuda_graph=cuda_graph)
        dev = self.device
        assert tuple(W_last.shape) == (1536, 128) and tuple(b_last.shape) == (1536,)
        self.wt16 = W_last.detach().t().to(dev).half().contiguous()     # [128, 1536] (K0r B operand)
        wt32 = W_last.detach().t().to(dev).float().contiguous()
        self.wt_lo = (wt32 - self.wt16.float()).half().contiguous() if RAD_SPLIT else None
        self.wl16 = W_last.detach().to(dev).half().contiguous()         # [1536, 128] (dh GEMM)
        self.bl = b_last.detach().to(dev).float().contiguous()
        self.bl16 = self.bl.half()
        self._dummy_r = torch.zeros(1, 1536, device=dev, dtype=torch.float16)   # K2t's unused radial argument
        if RAD_FWD == "k0rc":
            from dynamis_model.nnp.uma_fused.k0r_cute import permute_w
            self.wperm16, self.bperm = permute_w(W_last.detach().to(dev).float(), b_last.detach().to(dev).float())
            assert not RAD_SPLIT, "RAD_FWD=k0rc: single-pass FP16 radial GEMM only"
        self._hbuf = None
        self.k0_fill = self._k0_fill if RAD_FWD == "k0rc" else None

    def prepare_graph(self, edge_index, wigner, wigner_inv_env, radial=None):
        """topology + packed wigner / dinv (cached across layers as in FusedEdgeBlockV3); no radial packing"""
        topo = self.prepare_topology(edge_index)
        E = edge_index.shape[1]
        g = dict(topo)
        hit = _GEO_CACHE.get(self.device)
        if (hit is not None and hit[0] is wigner and hit[1] == wigner._version and hit[2] is wigner_inv_env
                and hit[3] == wigner_inv_env._version and hit[4] is topo):
            d, dinv = hit[5]
            GEO_STATS["hit"] += 1
        else:
            d = wigner.reshape(E, 81).float().index_select(0, topo["pc"])
            dinv = self._pack(topo, wigner_inv_env.reshape(E, 81).float())
            _GEO_CACHE[self.device] = (wigner, wigner._version, wigner_inv_env, wigner_inv_env._version, topo,
                                       (d, dinv))
            GEO_STATS["miss"] += 1
        g.update(d=d, dinv=dinv)
        return g

    # hooks used by fused_block_v3's capacity mode (_fwd_cap / _bwd_split_raw)
    def radial_fill(self, h, pc, r_out, cnt):
        if RAD_FWD == "k0rc":   # K0r computes the radial inside the graph body (k0_fill): stage h at a fixed address
            n = r_out.shape[0]
            if self._hbuf is None or self._hbuf.shape[0] != n:
                self._hbuf = torch.zeros(n, 128, device=self.device, dtype=torch.float32)
            self._hbuf[:h.shape[0]].copy_(h.detach())
            return
        rad_gemm(h.detach().contiguous(), pc, self.wt16, self.bl, r_out, cnt, wt_lo=self.wt_lo)

    def _k0_fill(self, g, x16, A, cnt):
        """cap-mode hook (fused_block_v3._fwd_graph_body): CuTe K0r writes A and the FP16 packed radial g["r"]"""
        from dynamis_model.nnp.uma_fused.k0r_cute import k0r_cute
        from dynamis_model.nnp.uma_fused.fused_block_v3 import _tile_count
        k0r_cute(self.wperm16, self.bperm, self._hbuf, g["pc"], g["src"], g["tgt"], g["d"], x16, A, g["r"],
                 cnt if cnt is not None else _tile_count(g), self.num_ctas)

    def s3_rad(self, x, g, da, orig, num_out):
        from dynamis_model.nnp.uma_fused.node_geo_cu_rad import node_geo_cu_rad
        dx, dD, drad16 = node_geo_cu_rad(x, g["d"], da, g["r"], g["csr"], orig, num_out)
        return dx, dD, dh_gemm(drad16, self.wl16, orig, num_out)

    @staticmethod
    def fwd_impl(blk, x, edge_index, wigner, wigner_inv_env, h, graph=None):
        if blk.cuda_graph == "cap" and graph is None:
            return FusedEdgeBlockV3.fwd_impl(blk, x, edge_index, wigner, wigner_inv_env, h)
        return _fwd_rad(blk, x, edge_index, wigner, wigner_inv_env, h, graph)

    @staticmethod
    def bwd_impl(blk, state, dOut):
        if state.get("graphed") == "cap":
            return FusedEdgeBlockV3.bwd_impl(blk, state, dOut)
        return _bwd_rad(blk, state, dOut)

    def apply(self, x, edge_index, wigner, wigner_inv_env, h, graph=None):
        assert self.cuda_graph is False, "cap mode: use .op (custom-op path)"
        return _RadFn.apply(x, wigner, wigner_inv_env, h, self, edge_index, graph)

    def __call__(self, x, edge_index, wigner, wigner_inv_env, h, graph=None):
        return _fwd_rad(self, x, edge_index, wigner, wigner_inv_env, h, graph)[0]


def k0_rad_launch(blk, g, x16, h, A, r16=None, cnt=None):
    Ep = g["slot"].numel()
    assert h.dim() == 2 and h.shape[1] == 128 and h.is_contiguous()
    kw = dict(cnt_ptr=cnt, DYN=True) if cnt is not None else {}
    k0r[(Ep // K0R_BE,)](x16, g["src"], g["tgt"], g["d"], h, g["pc"], blk.wt16, blk.bl, A,
                         r16 if r16 is not None else blk._dummy_r, BE=K0R_BE, SAVE_R=int(r16 is not None),
                         num_warps=K0R_NW, **kw)


def _fwd_rad(blk, x, edge_index, wigner, wigner_inv_env, h, graph=None):
    from dynamis_model.nnp.uma_fused.fused_block_v3 import _k2_host
    k2_host = _k2_host()
    g = graph if graph is not None else blk.prepare_graph(edge_index, wigner, wigner_inv_env)
    dev, H, C = blk.device, blk.H, blk.C
    Ep = g["slot"].numel()
    x16 = x.detach().half().contiguous()
    hc = h.detach().contiguous()
    A = torch.empty(Ep, 2304, device=dev, dtype=torch.float16)
    if RAD_FWD == "k0r":     # radial computed inside K0 (tl.dot per chunk); slower so far (NOTES_RAD 3.)
        r16 = torch.empty(Ep, 1536, device=dev, dtype=torch.float16) if SAVE_R else None
        k0_rad_launch(blk, g, x16, hc, A, r16)
    elif RAD_FWD == "k0rc":  # CuTe K0r: radial GEMM on tensor cores (TMEM), A + FP16 radial for S3 in one kernel
        from dynamis_model.nnp.uma_fused.k0r_cute import k0r_cute
        r16 = torch.empty(Ep, 1536, device=dev, dtype=torch.float16) if SAVE_R else None
        k0r_cute(blk.wperm16, blk.bperm, hc.float().contiguous(), g["pc"], g["src"], g["tgt"], g["d"], x16, A, r16,
                 _tile_count(g), blk.num_ctas)
    else:                    # "gemm": gather-GEMM writes FP16 packed radial, then the unchanged K0
        r16 = rad_gemm(hc, g["pc"], blk.wt16, blk.bl, torch.empty(Ep, 1536, device=dev, dtype=torch.float16),
                       wt_lo=blk.wt_lo)
        k0[(Ep // K0_BE,)](x16, g["src"], g["tgt"], g["d"], r16, A, BE=K0_BE, SCALE=1, num_warps=K0_NW)
        if not SAVE_R:
            r16 = None
    sz = _ilv_alloc(Ep, 9 * H, torch.float16, dev)
    sg = _ilv_alloc(Ep, 2 * H, torch.float16, dev)
    blk.k1(A, sz, sg)
    del A
    out = torch.zeros(x.shape[0], 9, C, device=dev)
    wt = blk.weights
    args = [wt[k] for k in ("wg", "w1", "w2", "ws", "v1", "v2", "v0", "b0", "c0")]
    args += [x16, g["src"], g["tgt"], g["d"], blk._dummy_r, g["dinv"], g["slot"], g["tile_nodes"], out, blk._dbg,
             _tile_count(g), sz, sg, blk._dummy_v]
    _k2(blk, k2_host, args)
    state = dict(g=g, save=(sz, sg, None), x=x.detach(), r16=r16, h=None if SAVE_R else hc,
                 shapes=(wigner.shape, wigner_inv_env.shape, h.shape, edge_index.shape[1]), hdtype=h.dtype)
    return out, state


def _bwd_rad(blk, state, dOut):
    from dynamis_model.nnp.uma_fused.node_bwd import build_csr
    from dynamis_model.nnp.uma_fused.node_geo_cu_rad import node_geo_cu_rad
    from dynamis_model.nnp.uma_fused.split_s1_cu import s1_cu
    g, (sz, sg, _sv), x = state["g"], state["save"], state["x"]
    dev = blk.device
    Ep = g["slot"].numel()
    ws, wis, hs, E = state["shapes"]
    dOut = dOut.contiguous().float()
    topo = blk._topo if getattr(blk, "_topo", None) is not None and blk._topo["perm"] is g["perm"] else g
    if "csr" not in topo:
        topo["csr"] = build_csr(g["src"], g["tgt"], g["perm"] >= 0, x.shape[0])
    if "orig" not in topo:
        topo["orig"] = g["perm"].to(torch.int32).contiguous()
    orig = topo["orig"]
    dh, ddinv = s1_cu(blk.s1w, sz, sg, g["dinv"], g["tgt"], dOut, orig, E)
    da = [torch.empty(Ep, n, device=dev, dtype=torch.float16) for n in (768, 1024, 512)]
    flag = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    try:
        torch.mm(dh[:, :640], blk.W16[0], out=da[0])
        torch.mm(dh[:, 640:1152], blk.W16[1], out=da[1])
        torch.mm(dh[:, 1152:], blk.W16[2], out=da[2])
        r16 = state["r16"]
        if r16 is None:     # recompute the FP16 packed radial (cuBLAS, fp32 accumulation, FP16 out)
            r16 = torch.addmm(blk.bl16, state["h"].index_select(0, g["pc"]).half(), blk.wt16)
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flag
    dx, dD, drad16 = node_geo_cu_rad(x.float().contiguous(), g["d"], da, r16, topo["csr"], orig, E)
    del r16
    dhid = dh_gemm(drad16, blk.wl16, orig, E)
    return dx.to(x.dtype), dD.view(ws), ddinv.view(wis), dhid.view(hs).to(state["hdtype"])


class _RadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wigner, wigner_inv_env, h, blk, edge_index, graph):
        out, ctx.state = _fwd_rad(blk, x, edge_index, wigner, wigner_inv_env, h, graph)
        ctx.blk = blk
        return out

    @staticmethod
    def backward(ctx, dOut):
        state, ctx.state = ctx.state, None
        return _bwd_rad(ctx.blk, state, dOut) + (None, None, None)
