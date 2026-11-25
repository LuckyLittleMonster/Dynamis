"""S2+S3-tgt fusion (NOTES_S23.md, option (a)): da = dh . W computed per node-aligned 128-edge tile, the tgt half
consumed in the epilogue (dx[tgt] complete inside the tile, dD tgt part, dradial tgt half), only the src half
da_src [Ep, 9*128] FP16 (M-row order) is written; S3 then runs its src pass only (node_geo_src.py).

Epilogue math per M-row R (L = M_PERM[R], l-block j0..j0+nj, q = RAD_ROW[R]):
  A[e, s*nj + jj] = D[e, L, j0+jj] * [slot(e) == s] * valid(e)       (one-hot-D, [128, KP])
  X[s*nj + jj, c] = x[tile_nodes[s], j0+jj, c]                        ([KP, 128])
  y = A . X  (rotated tgt features),  dy = acc_t * r_tgt,  drad_q (+)= acc_t * y,
  dx_slot += A^T . dy,  dD[e, L, j] = (dy . X^T)[e, slot(e)*nj + j]
Small dots in tf32x3 (fp32-accurate), no atomics, fixed order -> deterministic.
"""
import os

import torch
import triton
import triton.language as tl

BK_ = int(os.environ.get("S23_BK", "64"))
NW_ = int(os.environ.get("S23_NW", "8"))
NS_ = int(os.environ.get("S23_NST", "3"))
PREC = os.environ.get("S23_PREC", "bf16x3")   # bf16x3 = explicit hi/lo bf16 split (3 dots); else tl.dot input_precision
ABL = int(os.environ.get("S23_ABL", "0"))   # timing ablation: 1 = GEMM + da_src store only, 2 = no small dots


@triton.jit
def _dot(a, b, acc, PREC: tl.constexpr):
    if PREC == "bf16x3":
        ah = a.to(tl.bfloat16)
        al = (a - ah.to(tl.float32)).to(tl.bfloat16)
        bh = b.to(tl.bfloat16)
        bl = (b - bh.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(ah, bh, acc)
        acc = tl.dot(ah, bl, acc)
        acc = tl.dot(al, bh, acc)
    elif PREC == "fp16":      # single FP16-operand dot (the K2-forward style reduction MMA)
        acc = tl.dot(a.to(tl.float16), b.to(tl.float16), acc)
    elif PREC == "fp16x2":    # FP16 dy/coef, X split hi/lo (y and dD keep x accurate)
        bh = b.to(tl.float16)
        acc = tl.dot(a.to(tl.float16), bh, acc)
        acc = tl.dot(a.to(tl.float16), (b - bh.to(tl.float32)).to(tl.float16), acc)
    else:
        acc = tl.dot(a, b, acc, input_precision=PREC)
    return acc


@triton.jit
def _row(dh_ptr, w_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
         R: tl.constexpr, L: tl.constexpr, KOFF: tl.constexpr, K: tl.constexpr, WN: tl.constexpr,
         RP: tl.constexpr, Q: tl.constexpr, FIRSTQ: tl.constexpr, LASTQ: tl.constexpr, J0: tl.constexpr,
         NJ: tl.constexpr, BK: tl.constexpr, RAD16: tl.constexpr, PREC: tl.constexpr, ABL: tl.constexpr):
    c = tl.arange(0, 128)
    acc_s = tl.zeros([128, 128], tl.float32)
    acc_t = tl.zeros([128, 128], tl.float32)
    for k in range(0, K, BK):
        kk = k + tl.arange(0, BK)
        a = tl.load(dh_ptr + offs_e[:, None] * 1408 + KOFF + kk[None, :])
        bs = tl.load(w_ptr + kk[:, None] * WN + RP * 256 + c[None, :])
        bt = tl.load(w_ptr + kk[:, None] * WN + RP * 256 + 128 + c[None, :])
        acc_s = tl.dot(a, bs, acc_s)
        acc_t = tl.dot(a, bt, acc_t)
    tl.store(das_ptr + offs_e[:, None] * 1152 + R * 128 + c[None, :], acc_s.to(tl.float16))
    if ABL == 1:
        tl.store(das_ptr + offs_e[:, None] * 1152 + R * 128 + c[None, :], acc_t.to(tl.float16))
        return dxacc, dr, tl.zeros([128, X.shape[0]], tl.float32)
    A = tl.load(d_ptr + offs_e[:, None] * 81 + L * 9 + J0 + kj[None, :], mask=sel, other=0.0)
    r = tl.load(r_ptr + offs_e[:, None] * 1536 + Q * 256 + 128 + c[None, :]).to(tl.float32)
    dy = tl.where(valid[:, None], acc_t * r, 0.0)
    if ABL == 2:
        y = acc_t
    else:
        y = _dot(A, X, tl.zeros([128, 128], tl.float32), PREC)
    if FIRSTQ:
        dr = acc_t * y
    else:
        dr = dr + acc_t * y
    if LASTQ:
        if RAD16:
            tl.store(drad_ptr + offs_e[:, None] * 1536 + Q * 256 + 128 + c[None, :], dr.to(tl.float16),
                     mask=valid[:, None])
        else:
            tl.store(drad_ptr + orig.to(tl.int64)[:, None] * 1536 + Q * 256 + 128 + c[None, :], dr,
                     mask=valid[:, None])
    if ABL == 2:
        P = tl.zeros([128, X.shape[0]], tl.float32) + tl.sum(dy, axis=1)[:, None]
    else:
        dxacc = _dot(tl.trans(A), dy, dxacc, PREC)
        P = _dot(dy, tl.trans(X), tl.zeros([128, X.shape[0]], tl.float32), PREC)                       # [128, KP]
    return dxacc, dr, P


@triton.jit
def _dd_store(dD_ptr, P, sel, kj, orig, valid, L: tl.constexpr, J0: tl.constexpr, NJ: tl.constexpr):
    for jj in tl.static_range(NJ):
        v = tl.sum(tl.where(sel & (kj[None, :] == jj), P, 0.0), axis=1)
        tl.store(dD_ptr + orig.to(tl.int64) * 81 + L * 9 + J0 + jj, v, mask=valid)


@triton.jit
def _block_setup(x_ptr, tn_ptr, t, slot, valid, NJ: tl.constexpr, J0: tl.constexpr, KP: tl.constexpr):
    c = tl.arange(0, 128)
    k = tl.arange(0, KP)
    ks = k // NJ
    kj = k - ks * NJ
    kv = ks < 7
    nodes = tl.load(tn_ptr + t * 7 + ks, mask=kv, other=-1)
    kval = kv & (nodes >= 0)
    X = tl.load(x_ptr + nodes.to(tl.int64)[:, None] * 1152 + (J0 + kj)[:, None] * 128 + c[None, :],
                mask=kval[:, None], other=0.0)
    sel = valid[:, None] & (slot[:, None] == ks[None, :]) & kv[None, :]
    return kj, nodes, kval, X, sel


@triton.jit
def _dx_store(dx_ptr, dxacc, nodes, kval, kj, J0: tl.constexpr):
    c = tl.arange(0, 128)
    tl.store(dx_ptr + nodes.to(tl.int64)[:, None] * 1152 + (J0 + kj)[:, None] * 128 + c[None, :], dxacc,
             mask=kval[:, None])


@triton.jit
def _s23_kernel(dh_ptr, w0_ptr, w1_ptr, w2_ptr, d_ptr, r_ptr, x_ptr, slot_ptr, tn_ptr, orig_ptr, cnt_ptr,
                dx_ptr, dD_ptr, drad_ptr, das_ptr,
                HAS_CNT: tl.constexpr, RAD16: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, ABL: tl.constexpr):
    t = tl.program_id(0)
    if HAS_CNT:
        if t >= tl.load(cnt_ptr):
            return
    offs_e = t.to(tl.int64) * 128 + tl.arange(0, 128)
    orig = tl.load(orig_ptr + offs_e)
    valid = orig >= 0
    slot = tl.load(slot_ptr + offs_e)
    dr = tl.zeros([128, 128], tl.float32)
    # ---- l = 0: R0 (L0, m0, q0)
    kj, nodes, kval, X, sel = _block_setup(x_ptr, tn_ptr, t, slot, valid, 1, 0, 16)
    dxacc = tl.zeros([16, 128], tl.float32)
    dxacc, dr, P = _row(dh_ptr, w0_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        0, 0, 0, 640, 768, 0, 0, True, True, 0, 1, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 0, 0, 1)
    _dx_store(dx_ptr, dxacc, nodes, kval, kj, 0)
    # ---- l = 1: R1 (L2, m0, q1), R3 (L3, m1, q3), R5 (L1, m1, q3)
    kj, nodes, kval, X, sel = _block_setup(x_ptr, tn_ptr, t, slot, valid, 3, 1, 32)
    dxacc = tl.zeros([32, 128], tl.float32)
    dxacc, dr, P = _row(dh_ptr, w0_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        1, 2, 0, 640, 768, 1, 1, True, True, 1, 3, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 2, 1, 3)
    dxacc, dr, P = _row(dh_ptr, w1_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        3, 3, 640, 512, 1024, 0, 3, True, False, 1, 3, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 3, 1, 3)
    dxacc, dr, P = _row(dh_ptr, w1_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        5, 1, 640, 512, 1024, 2, 3, False, True, 1, 3, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 1, 1, 3)
    _dx_store(dx_ptr, dxacc, nodes, kval, kj, 1)
    # ---- l = 2: R2 (L6, m0, q2), R4 (L7, m1, q4), R6 (L5, m1, q4), R7 (L8, m2, q5), R8 (L4, m2, q5)
    kj, nodes, kval, X, sel = _block_setup(x_ptr, tn_ptr, t, slot, valid, 5, 4, 64)
    dxacc = tl.zeros([64, 128], tl.float32)
    dxacc, dr, P = _row(dh_ptr, w0_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        2, 6, 0, 640, 768, 2, 2, True, True, 4, 5, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 6, 4, 5)
    dxacc, dr, P = _row(dh_ptr, w1_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        4, 7, 640, 512, 1024, 1, 4, True, False, 4, 5, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 7, 4, 5)
    dxacc, dr, P = _row(dh_ptr, w1_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        6, 5, 640, 512, 1024, 3, 4, False, True, 4, 5, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 5, 4, 5)
    dxacc, dr, P = _row(dh_ptr, w2_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        7, 8, 1152, 256, 512, 0, 5, True, False, 4, 5, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 8, 4, 5)
    dxacc, dr, P = _row(dh_ptr, w2_ptr, d_ptr, r_ptr, das_ptr, drad_ptr, offs_e, orig, valid, sel, kj, X, dxacc, dr,
                        8, 4, 1152, 256, 512, 1, 5, False, True, 4, 5, BK, RAD16, PREC, ABL)
    _dd_store(dD_ptr, P, sel, kj, orig, valid, 4, 4, 5)
    _dx_store(dx_ptr, dxacc, nodes, kval, kj, 4)


def s23_tgt(W16, dh, x, d, r, slot, tile_nodes, orig, num_out, cnt=None, rad16=False):
    """returns dx [N,9,128] fp32 (tgt contributions; zeros for nodes without in-edges), dD [num_out,81] fp32
    (tgt part, off-block zero), drad (fp32 [num_out,1536] orig order, or FP16 [Ep,1536] packed if rad16; tgt halves
    only), da_src FP16 [Ep, 1152] (M-row r at columns r*128)"""
    Ep = dh.shape[0]
    dev = dh.device
    assert dh.shape[1] == 1408 and dh.is_contiguous() and r.dim() == 2 and r.shape[1] == 1536
    N = x.shape[0]
    dx = torch.zeros(N, 9, 128, device=dev, dtype=torch.float32)
    dD = torch.zeros(num_out, 81, device=dev, dtype=torch.float32)
    if rad16:
        drad = torch.empty(Ep, 1536, device=dev, dtype=torch.float16)
    else:
        drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    das = torch.empty(Ep, 1152, device=dev, dtype=torch.float16)
    T = Ep // 128
    _s23_kernel[(T,)](dh, W16[0], W16[1], W16[2], d, r, x, slot, tile_nodes, orig,
                      cnt if cnt is not None else orig, dx, dD, drad, das,
                      HAS_CNT=cnt is not None, RAD16=rad16, BK=BK_, PREC=PREC, ABL=ABL, num_warps=NW_, num_stages=NS_)
    return dx, dD, drad, das
