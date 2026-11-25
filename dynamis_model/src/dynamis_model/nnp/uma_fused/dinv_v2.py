"""Contract-v2 dDinv (no saved conv2 output v), Triton, one program per 128-edge packed tile.

    dDinv[e, i, L(R)] = <dOut[tgt, i, :], v_R[e, :]>,   v_R = z_m V_m[R]^T (+ c0_r for the m0 rows)
                      = sum_k z_m[e, k] Wt[slot, i, R, k] + <dOut[tgt, i], c0_r>
    Wt[slot, i, R, :] = dOut[node(slot), i, :] V_m[R rows]       (per tile: <= 7 nodes x 9 rows = 63 <= 64)
    z = SiLU(zp) for M0, zp * g for M1..M8                         (saved zp / g, FP16, tile-blocked ilv)

Per tile and M-row R: Wt_chunk = T[64 (slot,i), C] . V_m[R rows, k-chunk]   (tl.dot, FP16 in / fp32 acc)
                      acc[128 e, 64 (slot,i)] += Z_chunk[128, 128] . Wt_chunk^T
then every edge picks the 9 columns of its own slot. Verified identity: check_bwd_fused_math.py (1b).
Only block-diagonal (i, L) entries are non-zero; all 81 entries of real edges are written (off-block
as 0) in the ORIGINAL edge order via orig (= perm, -1 for padding). Deterministic (no atomics).
"""

import torch
import triton
import triton.language as tl

from dynamis_model.nnp.uma_fused.reference import M_PERM

ZC, GC = 9 * 128, 2 * 128  # save_z / save_g columns


@triton.jit
def _row(acc_out, colid, T, z_tile, g_tile, el, cc, sl, v_ptr, c0_ptr,
         MFIRST: tl.constexpr, NROWS: tl.constexpr, R: tl.constexpr, LR: tl.constexpr,
         LO: tl.constexpr, HI: tl.constexpr, IS_M0: tl.constexpr, C: tl.constexpr):
    KM: tl.constexpr = NROWS * C
    r: tl.constexpr = R - MFIRST
    rows = tl.arange(0, 64)
    acc = tl.zeros((128, 64), dtype=tl.float32)
    for kc in tl.static_range(NROWS):
        MZ = MFIRST + kc
        col = MZ * C + cc
        zp = tl.load(z_tile + (col // 8)[None, :] * 1024 + el[:, None] * 8 + (col % 8)[None, :]).to(tl.float32)
        if MZ == 0:
            z = zp * tl.sigmoid(zp)
        else:
            GI = 1 if (MZ % 2 == 0 or MZ >= 6) else 0
            gcol = GI * C + cc
            g = tl.load(g_tile + (gcol // 8)[None, :] * 1024 + el[:, None] * 8 + (gcol % 8)[None, :]).to(tl.float32)
            z = zp * g
        vch = tl.load(v_ptr + (r * C + cc)[:, None] * KM + (kc * C + cc)[None, :])     # [C (c), C (k)] fp16
        wt = tl.dot(T, vch)                                                              # [64, C(k)] fp32
        acc = tl.dot(z.to(tl.float16), tl.trans(wt.to(tl.float16)), acc)                # [128, 64]
    if IS_M0:
        c0 = tl.load(c0_ptr + r * C + cc)
        bias = tl.sum(T.to(tl.float32) * c0[None, :], 1)                                 # [64]
        acc = acc + bias[None, :]
    for i in tl.static_range(9):
        if i >= LO and i < HI:
            sel = rows[None, :] == (sl * 9 + i)[:, None]
            v = tl.sum(tl.where(sel, acc, 0.0), 1)                                       # [128]
            acc_out = tl.where(colid[None, :] == i * 9 + LR, v[:, None], acc_out)
    return acc_out


@triton.jit
def _dinv_v2_kernel(z_ptr, g_ptr, dout_ptr, tn_ptr, slot_ptr, orig_ptr, v0_ptr, v1_ptr, v2_ptr, c0_ptr, out_ptr,
                    C: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    el = tl.arange(0, 128)
    cc = tl.arange(0, C)
    ee = t * 128 + el
    sl = tl.load(slot_ptr + ee)
    eo = tl.load(orig_ptr + ee).to(tl.int64)
    rows = tl.arange(0, 64)
    srow = rows // 9
    node = tl.load(tn_ptr + t * 7 + srow, mask=rows < 63, other=-1).to(tl.int64)
    T = tl.load(dout_ptr + node[:, None] * (9 * C) + (rows % 9)[:, None] * C + cc[None, :],
                mask=(node >= 0)[:, None], other=0.0).to(tl.float16)                      # [64 (slot,i), C]
    z_tile = z_ptr + t * (128 * 9 * C)
    g_tile = g_ptr + t * (128 * 2 * C)
    colid = tl.arange(0, 128)
    out = tl.zeros((128, 128), dtype=tl.float32)
    # (m-block first M-row, rows in block, M-row R, L(R), l-block [LO, HI) of L(R))
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v0_ptr, c0_ptr, 0, 3, 0, 0, 0, 1, True, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v0_ptr, c0_ptr, 0, 3, 1, 2, 1, 4, True, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v0_ptr, c0_ptr, 0, 3, 2, 6, 4, 9, True, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v1_ptr, c0_ptr, 3, 4, 3, 3, 1, 4, False, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v1_ptr, c0_ptr, 3, 4, 4, 7, 4, 9, False, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v1_ptr, c0_ptr, 3, 4, 5, 1, 1, 4, False, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v1_ptr, c0_ptr, 3, 4, 6, 5, 4, 9, False, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v2_ptr, c0_ptr, 7, 2, 7, 8, 4, 9, False, C)
    out = _row(out, colid, T, z_tile, g_tile, el, cc, sl, v2_ptr, c0_ptr, 7, 2, 8, 4, 4, 9, False, C)
    tl.store(out_ptr + eo[:, None] * 81 + colid[None, :], out, mask=(eo >= 0)[:, None] & (colid[None, :] < 81))


assert M_PERM == (0, 2, 6, 3, 7, 1, 5, 8, 4)  # the L(R) constants above


def dinv_v2(save_z, save_g, dout, tile_nodes, slot, orig, V0, V1, V2, c0, num_out, nw=8):
    """save_z (Ep/128, 144, 128, 8) fp16, save_g (Ep/128, 32, 128, 8) fp16 (tile-blocked ilv),
    dout [N, 9, C] (fp16 / fp32), tile_nodes [Ep/128, 7] int32, slot [Ep] int32, orig [Ep] int32
    (packed -> original edge, -1 = padding), V0 [3C, 3H], V1 [4C, 4H], V2 [2C, 2H] fp16, c0 [3C] fp32.
    Returns dDinv [num_out, 81] fp32 (all entries of real edges written, off-block = 0)."""
    Ep = slot.numel()
    C = dout.shape[2]
    out = torch.empty(num_out, 81, device=dout.device, dtype=torch.float32)
    _dinv_v2_kernel[(Ep // 128,)](save_z, save_g, dout.contiguous(), tile_nodes, slot, orig,
                                  V0, V1, V2, c0, out, C=C, num_warps=nw)
    return out
