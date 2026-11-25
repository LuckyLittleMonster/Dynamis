"""Round-2 split backward, stages S0 + S1 (Triton), contract v2 (no saved v).

S0 (per node, cuBLAS):  Wt[n, (m, pair p = (i, R)), :] = dOut[n, i, :] . V_m[R rows]   (FP16, K_m values)
                        ct[n, p] = <dOut[n, i, :], c0_R>  for the 9 m0 pairs (fp32)
S1 (per 64-edge half of a node-aligned 128-edge tile, B tile = the tile nodes' Wt rows):
    for m-block m, z-row r' of m:   B[(s, p), h] = Wt[tile_node s, (m, p), r' H + h]      (7 x 16 rows)
        dz_r'  = Coef_m . B           Coef_m[e, (s, p)] = Dinv[e, i_p, L(R_p)] * (slot(e) == s)
        dzp    = dz * act'(zp) ;  dsg[gate(r')] += dz * zp ;  z = act(zp) * g
        P_m   += z . B^T              -> dDinv[e, i_p, L(R_p)] = P_m[e, (slot(e), p)] (+ ct for m0)
    dgate = dsg * g (1 - g)
Outputs: dh [Ep, 1408] FP16 row-major = [dgate 256 | dzp M0..M8 1152] (A operand of the S2 GEMMs),
dDinv [E, 81] fp32 original edge order, block-diagonal entries written, others zero.
Every value is produced by exactly one program in a fixed order -> deterministic.
"""
import torch
import triton
import triton.language as tl

from dynamis_model.nnp.uma_fused.reference import GATE_IDX, L_FROM_M, M_PERM

LB = [0, 1, 1, 1, 2, 2, 2, 2, 2]
BLK = {0: (0, 1), 1: (1, 4), 2: (4, 9)}
M_ROWS = ((0, 1, 2), (3, 4, 5, 6), (7, 8))
K_M = (384, 512, 256)


def _pairs():
    """per m-block: list of (i, R) in storage order (R-major, i ascending)"""
    out = []
    for rows in M_ROWS:
        ps = []
        for R in rows:
            lo, hi = BLK[LB[M_PERM[R]]]
            ps += [(i, R) for i in range(lo, hi)]
        out.append(ps)
    return out


PAIRS = _pairs()
NPAIR = tuple(len(p) for p in PAIRS)                 # 9, 16, 10
BASE = (0, NPAIR[0] * K_M[0], NPAIR[0] * K_M[0] + NPAIR[1] * K_M[1])
WT_COLS = BASE[2] + NPAIR[2] * K_M[2]               # 14208


class S1Weights:
    def __init__(self, w, dev):
        C = w.C
        self.V = [w.V0.to(dev).half(), w.V1.to(dev).half(), w.V2.to(dev).half()]   # [rows*C, K_m]
        self.c0 = w.c0.to(dev).float()
        tabs = []
        for m in range(3):
            t = [0] * 16
            for p, (i, R) in enumerate(PAIRS[m]):
                t[p] = i * 9 + M_PERM[R]              # dinv / dDinv offset i*9 + L(R)
            tabs += t
        self.tab = torch.tensor(tabs, dtype=torch.int32, device=dev)
        # per-R segments for S0: (m, R, i range, pair offset)
        self.segs = []
        for m in range(3):
            p0 = 0
            for R in M_ROWS[m]:
                lo, hi = BLK[LB[M_PERM[R]]]
                r = R - M_ROWS[m][0]
                self.segs.append((m, R, lo, hi, p0, self.V[m][r * C:(r + 1) * C].contiguous()))
                p0 += hi - lo
        self.C = C


def s0_wt(s1w, dOut):
    """Wt [N, 14208] FP16 and ct [N, 16] fp32 (m0 pairs)"""
    N = dOut.shape[0]
    C = s1w.C
    d16 = dOut.half()
    Wt = torch.empty(N, WT_COLS, device=dOut.device, dtype=torch.float16)
    for m, R, lo, hi, p0, Vr in s1w.segs:
        nb = hi - lo
        o = torch.mm(d16[:, lo:hi].reshape(N * nb, C), Vr)          # [N*nb, K_m]
        Wt[:, BASE[m] + p0 * K_M[m]: BASE[m] + (p0 + nb) * K_M[m]] = o.view(N, nb * K_M[m])
    ct = torch.zeros(N, 16, device=dOut.device, dtype=torch.float32)
    for p, (i, R) in enumerate(PAIRS[0]):
        ct[:, p] = dOut[:, i, :].float() @ s1w.c0[R * C:(R + 1) * C]
    return Wt, ct


@triton.jit
def _s1_mblock(sz_ptr, sg_ptr, dinv_ptr, wt_ptr, ct_ptr, tab_ptr, dh_ptr, ddinv_ptr, e, eo, ok, selc, pc, tnv, tn64,
               zbase, gbase, dsg0, dsg1, M: tl.constexpr, NP: tl.constexpr, KM: tl.constexpr, WB: tl.constexpr,
               R0: tl.constexpr, NR: tl.constexpr, BE: tl.constexpr):
    hh = tl.arange(0, 128)
    pv = pc < NP
    doff = tl.load(tab_ptr + M * 16 + pc)                                        # [128]
    cmask = selc & pv[None, :]
    coef = tl.load(dinv_ptr + e[:, None] * 81 + doff[None, :], mask=cmask, other=0.0).to(tl.float16)
    bmask = (tnv & pv)[:, None]
    brow = tn64 * 14208 + WB + pc * KM                                            # [128] row bases
    acc = tl.zeros((BE, 128), dtype=tl.float32)
    for rr in tl.static_range(NR):
        R = R0 + rr
        B = tl.load(wt_ptr + brow[:, None] + rr * 128 + hh[None, :], mask=bmask, other=0.0)   # [(s,p), h]
        dz = tl.dot(coef, B)                                                       # [BE, h]
        col = R * 128 + hh
        zp = tl.load(sz_ptr + zbase[:, None] + ((col // 8) * 1024 + col % 8)[None, :]).to(tl.float32)
        if R == 0:
            sgm = tl.sigmoid(zp)
            z = zp * sgm
            dzp = dz * (sgm * (1.0 + zp * (1.0 - sgm)))
        elif (R == 1) or (R == 3) or (R == 5):
            g = tl.load(sg_ptr + gbase[:, None] + ((hh // 8) * 1024 + hh % 8)[None, :]).to(tl.float32)
            z = zp * g
            dzp = dz * g
            dsg0 += dz * zp
        else:
            gcol = 128 + hh
            g = tl.load(sg_ptr + gbase[:, None] + ((gcol // 8) * 1024 + gcol % 8)[None, :]).to(tl.float32)
            z = zp * g
            dzp = dz * g
            dsg1 += dz * zp
        tl.store(dh_ptr + e[:, None] * 1408 + 256 + R * 128 + hh[None, :], dzp.to(tl.float16))
        acc += tl.dot(z.to(tl.float16), tl.trans(B))                              # [BE, (s,p)]
    if M == 0:
        ctv = tl.load(ct_ptr + tn64[None, :] * 16 + pc[None, :], mask=(tnv & pv)[None, :], other=0.0)
        acc += ctv
    sel = tl.where(cmask, acc, 0.0)
    v = tl.sum(tl.reshape(sel, (BE, 8, 16)), axis=1)                               # [BE, 16]
    p16 = tl.arange(0, 16)
    off16 = tl.load(tab_ptr + M * 16 + p16)
    tl.store(ddinv_ptr + tl.where(ok, eo, 0).to(tl.int64)[:, None] * 81 + off16[None, :], v,
             mask=ok[:, None] & (p16 < NP)[None, :])
    return dsg0, dsg1


@triton.jit
def _s1_kernel(sz_ptr, sg_ptr, dinv_ptr, slot_ptr, tn_ptr, orig_ptr, wt_ptr, ct_ptr, tab_ptr,
               dh_ptr, ddinv_ptr, BE: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // (128 // BE)
    e = (pid * BE + tl.arange(0, BE)).to(tl.int64)          # packed edge ids [BE]
    hh = tl.arange(0, 128)
    cs = tl.arange(0, 128)                                  # (slot, pair) columns: s = cs // 16, p = cs % 16
    sc = cs // 16
    pc = cs % 16
    slot = tl.load(slot_ptr + e)
    eo = tl.load(orig_ptr + e)
    ok = eo >= 0
    tn = tl.load(tn_ptr + t * 7 + sc, mask=sc < 7, other=-1)
    tnv = tn >= 0
    tn64 = tl.where(tnv, tn, 0).to(tl.int64)
    el = e % 128
    zbase = (e // 128) * (128 * 1152) + el * 8              # ilv8 (Ep/128, 144, 128, 8)
    gbase = (e // 128) * (128 * 256) + el * 8               # ilv8 (Ep/128, 32, 128, 8)
    selc = slot[:, None] == sc[None, :]
    dsg0 = tl.zeros((BE, 128), dtype=tl.float32)
    dsg1 = tl.zeros((BE, 128), dtype=tl.float32)
    args = (sz_ptr, sg_ptr, dinv_ptr, wt_ptr, ct_ptr, tab_ptr, dh_ptr, ddinv_ptr, e, eo, ok, selc, pc, tnv, tn64,
            zbase, gbase)
    dsg0, dsg1 = _s1_mblock(*args, dsg0, dsg1, 1, 16, 512, 3456, 3, 4, BE)
    dsg0, dsg1 = _s1_mblock(*args, dsg0, dsg1, 2, 10, 256, 11648, 7, 2, BE)
    dsg0, dsg1 = _s1_mblock(*args, dsg0, dsg1, 0, 9, 384, 0, 0, 3, BE)
    g0 = tl.load(sg_ptr + gbase[:, None] + ((hh // 8) * 1024 + hh % 8)[None, :]).to(tl.float32)
    g1c = 128 + hh
    g1 = tl.load(sg_ptr + gbase[:, None] + ((g1c // 8) * 1024 + g1c % 8)[None, :]).to(tl.float32)
    tl.store(dh_ptr + e[:, None] * 1408 + hh[None, :], (dsg0 * g0 * (1.0 - g0)).to(tl.float16))
    tl.store(dh_ptr + e[:, None] * 1408 + 128 + hh[None, :], (dsg1 * g1 * (1.0 - g1)).to(tl.float16))


def s1_dz_dinv(s1w, sz, sg, dinv, slot, tile_nodes, dOut, orig, E, be=None, nw=None):
    """-> dh [Ep, 1408] FP16 row-major, dDinv [E, 81] fp32 (orig order, off-block zero)"""
    import os
    be = be or int(os.environ.get("S1_BE", "64"))
    nw = nw or int(os.environ.get("S1_NW", "4"))
    dev = dOut.device
    Ep = slot.numel()
    Wt, ct = s0_wt(s1w, dOut)
    dh = torch.empty(Ep, 1408, device=dev, dtype=torch.float16)
    ddinv = torch.zeros(E, 81, device=dev, dtype=torch.float32)
    k = _s1_kernel[(Ep // be,)](sz, sg, dinv, slot, tile_nodes, orig, Wt, ct, s1w.tab, dh, ddinv, BE=be, num_warps=nw)
    if os.environ.get("S1_META") and not getattr(s1_dz_dinv, "_shown", False):
        s1_dz_dinv._shown = True
        print(f"S1 kernel be {be} nw {nw}: regs {k.n_regs} spills {k.n_spills} smem {k.metadata.shared}")
    return dh, ddinv


# ---- segment-major Wt (round 2, v2): one contiguous region per M-row R (9 segments, s1w.segs order),
# region = [N, nb, K_m] -> every S0 GEMM writes its output in place (no slice copies).
SEG_CUM = []
_c = 0
for _m, _rows in enumerate(M_ROWS):
    for _R in _rows:
        _lo, _hi = BLK[LB[M_PERM[_R]]]
        SEG_CUM.append(_c)
        _c += (_hi - _lo) * K_M[_m]
SEG_TOTAL = _c          # = WT_COLS = 14208


def s0_wt_seg(s1w, dOut):
    """Wt (segment-major, flat [N * 14208] FP16) and ct [N, 16] fp32"""
    N = dOut.shape[0]
    C = s1w.C
    d16 = dOut.half()
    blocks = {lo: d16[:, lo:hi].contiguous().view(-1, C) for lo, hi in BLK.values()}
    Wt = torch.empty(N * SEG_TOTAL, device=dOut.device, dtype=torch.float16)
    for k, (m, R, lo, hi, p0, Vr) in enumerate(s1w.segs):
        n0 = N * SEG_CUM[k]
        torch.mm(blocks[lo], Vr, out=Wt[n0: n0 + N * (hi - lo) * K_M[m]].view(N * (hi - lo), K_M[m]))
    if not hasattr(s1w, "ct_idx"):
        s1w.ct_idx = torch.tensor([i for i, _ in PAIRS[0]], device=dOut.device)
        s1w.ct_c0 = torch.stack([s1w.c0[R * C:(R + 1) * C] for _, R in PAIRS[0]])            # [9, C]
    ct = torch.zeros(N, 16, device=dOut.device, dtype=torch.float32)
    ct[:, :9] = (dOut[:, s1w.ct_idx, :].float() * s1w.ct_c0).sum(-1)
    return Wt, ct


# ---- l-block Wt (round 2, v3): one GEMM per l-block of i:  dOut[:, l-block] [N*nb, C] . Vcat_l [C, sumK_l]
# where Vcat_l concatenates V_m[R rows] of every M-row R whose L(R) is in block l (M-row order).
# region l = [N, nb, sumK_l]; pair (i, R) -> start_l + n*nb*sumK_l + (i-lo)*sumK_l + ROFF[R] + rr*128 + h.
LB_ROWS = {lb: [R for R in range(9) if LB[M_PERM[R]] == lb] for lb in range(3)}
LB_SUMK = {}
ROFF = {}
for _lb, _rs in LB_ROWS.items():
    _o = 0
    for _R in _rs:
        ROFF[_R] = _o
        _o += K_M[0 if _R < 3 else (1 if _R < 7 else 2)]
    LB_SUMK[_lb] = _o                                   # 384, 1408, 1920
LB_START = {0: 0, 1: 384, 2: 384 + 3 * 1408}            # x N


def s0_wt_lb(s1w, dOut):
    N = dOut.shape[0]
    C = s1w.C
    dev = dOut.device
    if not hasattr(s1w, "vcat"):
        s1w.vcat = {}
        for lb, rs in LB_ROWS.items():
            parts = []
            for R in rs:
                m = 0 if R < 3 else (1 if R < 7 else 2)
                r = R - M_ROWS[m][0]
                parts.append(s1w.V[m][r * C:(r + 1) * C])
            s1w.vcat[lb] = torch.cat(parts, 1).contiguous()          # [C, sumK]
        c0m = torch.zeros(9 * C, 16, device=dev, dtype=torch.float32)
        for p, (i, R) in enumerate(PAIRS[0]):
            c0m[i * C:(i + 1) * C, p] = s1w.c0[R * C:(R + 1) * C]
        s1w.c0m = c0m
    Wt = torch.empty(N * 14208, device=dev, dtype=torch.float16)
    for lb, (lo, hi) in BLK.items():
        nb = hi - lo
        a = dOut[:, lo:hi].to(torch.float16, memory_format=torch.contiguous_format).view(N * nb, C)
        s = N * LB_START[lb]
        torch.mm(a, s1w.vcat[lb], out=Wt[s: s + N * nb * LB_SUMK[lb]].view(N * nb, LB_SUMK[lb]))
    ct = torch.mm(dOut.reshape(N, 9 * C).float(), s1w.c0m)
    return Wt, ct


def s0_wt_lb32(s1w, dOut):
    """same layout as s0_wt_lb but fp32 Wt (TF32 GEMM: inputs rounded to 10-bit mantissa like FP16)"""
    N = dOut.shape[0]
    C = s1w.C
    dev = dOut.device
    s0_wt_lb(s1w, dOut[:1]) if not hasattr(s1w, "vcat") else None
    if not hasattr(s1w, "vcat32"):
        s1w.vcat32 = {lb: v.float() for lb, v in s1w.vcat.items()}
    Wt = torch.empty(N * 14208, device=dev, dtype=torch.float32)
    flag = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for lb, (lo, hi) in BLK.items():
            nb = hi - lo
            a = dOut[:, lo:hi].contiguous().view(N * nb, C)
            s = N * LB_START[lb]
            torch.mm(a, s1w.vcat32[lb], out=Wt[s: s + N * nb * LB_SUMK[lb]].view(N * nb, LB_SUMK[lb]))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = flag
    ct = torch.mm(dOut.reshape(N, 9 * C).float(), s1w.c0m)
    return Wt, ct
