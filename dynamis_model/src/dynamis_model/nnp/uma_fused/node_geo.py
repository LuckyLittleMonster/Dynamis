"""Round-2 node / geometry part of the UMA-s edge-block backward (Triton), replaces node_bwd.

One program per node n and side (one launch per side: tgt pass first writes dx / dD, the src
pass adds its part in a fixed order -> deterministic, no partial buffers, no atomics).
Per iteration BE = 8 edges of the node's CSR list x 16 L-rows (9 real) = 128-row tiles:

    Dst[(e,L), j]  = D[e, L, j]  (block-diagonal entries only)
    y   = Dst . x_n                         (K = 16)
    dy  = da * radial[q(L)],  prod = da * y
    dradial[(e,q)] = S . prod               (S sums the M-rows sharing a radial row)
    dD[(e,L), j]  += dy . x_n^T             (block-diagonal entries)
    dx_n^T        += dy^T . Dst             (accumulated over the node's edges in order)

da layouts (DA_L): 0 = row-major [Ep, 9*256] (M-row R, side, c); 1 = ilv16 (Ep/128, 144, 128, 16)
(cute_block_bwd_da output); 2 = three row-major tensors da0 [Ep,768], da1 [Ep,1024], da2 [Ep,512]
(cuBLAS output of the split chain).  radial layouts (R_L): 0 = row-major [Ep, 1536], 1 = ilv8
(Ep/128, 192, 128, 8) (contract v2).
"""

import torch
import triton
import triton.language as tl

from dynamis_model.nnp.uma_fused.reference import L_FROM_M, RAD_ROW


@triton.jit
def _da_off(e, R, side, c, DA_L: tl.constexpr):
    col = R * 256 + side * 128 + c
    if DA_L == 1:
        return (e // 128) * (128 * 2304) + (col // 16) * 2048 + (e % 128) * 16 + col % 16
    else:
        return e * 2304 + col


@triton.jit
def _node_geo_kernel(x_ptr, d_ptr, da_ptr, da1_ptr, da2_ptr, r_ptr, tab_ptr, orig_ptr, ptr, eidx,
                     dx_ptr, drad_ptr, dd_ptr,
                     SIDE: tl.constexpr, FIRST: tl.constexpr, DA_L: tl.constexpr, R_L: tl.constexpr,
                     BE: tl.constexpr, PREC: tl.constexpr, NST: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    C: tl.constexpr = 128
    ROWS: tl.constexpr = BE * 16
    rows = tl.arange(0, ROWS)
    el = rows // 16                     # edge slot in the iteration
    Lr = rows % 16                      # L index (0..8 real)
    cc = tl.arange(0, C)
    jj = tl.arange(0, 16)
    # tables: [0:16) M-row of L, [16:32) radial row of L, [32:48) l-block of index
    Rm = tl.load(tab_ptr + Lr)
    qL = tl.load(tab_ptr + 16 + Lr)
    lbL = tl.load(tab_ptr + 32 + Lr)
    lbj = tl.load(tab_ptr + 32 + jj)
    bd = (lbL[:, None] == lbj[None, :]) & (Lr[:, None] < 9) & (jj[None, :] < 9)     # [ROWS, 16]
    # S[(e', q), (e, L)] = (e' == e) & (q == q(L)) & L < 9
    S = ((el[:, None] == el[None, :]) & ((rows % 16)[:, None] == qL[None, :]) & (Lr[None, :] < 9)).to(tl.float32)
    x16 = tl.load(x_ptr + n * 9 * C + jj[:, None] * C + cc[None, :], mask=jj[:, None] < 9, other=0.0).to(tl.float32)
    dxT = tl.zeros((C, 16), dtype=tl.float32)
    start = tl.load(ptr + n)
    end = tl.load(ptr + n + 1)
    for k0 in tl.range(start, end, BE, num_stages=NST):
        k = k0 + el
        ev = k < end
        e = tl.load(eidx + k, mask=ev, other=0).to(tl.int64)
        eo = tl.load(orig_ptr + e, mask=ev, other=0).to(tl.int64)
        rv = ev & (Lr < 9)
        Dst = tl.load(d_ptr + e[:, None] * 81 + Lr[:, None] * 9 + jj[None, :], mask=bd & ev[:, None], other=0.0)
        if DA_L == 2:
            m0 = Rm < 3
            m1 = (Rm >= 3) & (Rm < 7)
            o0 = e * 768 + Rm * 256 + SIDE * 128
            o1 = e * 1024 + (Rm - 3) * 256 + SIDE * 128
            o2 = e * 512 + (Rm - 7) * 256 + SIDE * 128
            da = tl.load(da_ptr + o0[:, None] + cc[None, :], mask=(rv & m0)[:, None], other=0.0) \
                + tl.load(da1_ptr + o1[:, None] + cc[None, :], mask=(rv & m1)[:, None], other=0.0) \
                + tl.load(da2_ptr + o2[:, None] + cc[None, :], mask=(rv & (Rm >= 7))[:, None], other=0.0)
        else:
            da = tl.load(da_ptr + _da_off(e[:, None], Rm[:, None], SIDE, cc[None, :], DA_L), mask=rv[:, None],
                         other=0.0)
        da = da.to(tl.float32)
        rcol = qL[:, None] * 256 + SIDE * 128 + cc[None, :]
        if R_L == 1:
            roff = (e[:, None] // 128) * (128 * 1536) + (rcol // 8) * 1024 + (e[:, None] % 128) * 8 + rcol % 8
        else:
            roff = e[:, None] * 1536 + rcol
        r = tl.load(r_ptr + roff, mask=rv[:, None], other=0.0).to(tl.float32)
        y = tl.dot(Dst, x16, input_precision=PREC)
        dy = da * r
        drad = tl.dot(S, da * y, input_precision=PREC)
        qq = rows % 16
        tl.store(drad_ptr + eo[:, None] * 1536 + qq[:, None] * 256 + SIDE * 128 + cc[None, :], drad,
                 mask=(ev & (qq < 6))[:, None])
        dD = tl.dot(dy, tl.trans(x16), input_precision=PREC)
        doff = eo[:, None] * 81 + Lr[:, None] * 9 + jj[None, :]
        dmask = ev[:, None] & (Lr[:, None] < 9) & (jj[None, :] < 9)
        if FIRST:
            tl.store(dd_ptr + doff, tl.where(bd, dD, 0.0), mask=dmask)
        else:
            prev = tl.load(dd_ptr + doff, mask=bd & ev[:, None], other=0.0)
            tl.store(dd_ptr + doff, tl.where(bd, dD + prev, 0.0), mask=dmask)
        dxT += tl.dot(tl.trans(dy), Dst, input_precision=PREC)
    xo = dx_ptr + n * 9 * C + jj[None, :] * C + cc[:, None]
    if FIRST:
        tl.store(xo, dxT, mask=jj[None, :] < 9)
    else:
        tl.store(xo, dxT + tl.load(xo, mask=jj[None, :] < 9, other=0.0), mask=jj[None, :] < 9)


_TAB = {}


def _table(dev):
    if dev not in _TAB:
        lb = [0, 1, 1, 1, 2, 2, 2, 2, 2]
        t = [L_FROM_M[L] for L in range(9)] + [0] * 7
        t += [RAD_ROW[L_FROM_M[L]] for L in range(9)] + [15] * 7
        t += lb + [-1] * 7
        _TAB[dev] = torch.tensor(t, dtype=torch.int32, device=dev)
    return _TAB[dev]


def node_geo(x, d, da, radial, csr, orig, num_out, da_layout, r_layout, be=8, nw=4, nst=2, prec="tf32"):
    """x [N, 9, C] fp32, d [Ep, 81] fp32, da: tensor (layout 0 / 1) or tuple of 3 (layout 2),
    radial FP16 (layout r_layout), csr = node_bwd.build_csr(...) (ptr0, eidx0, ptr1, eidx1),
    orig [Ep] int32 packed -> original edge. Returns dx [N, 9, C], dD [E, 81] (full rows, off-block
    zero), dradial [E, 1536] fp32, all real edges written, original edge order."""
    dev = x.device
    N, _, C = x.shape
    assert C == 128
    tab = _table(dev)
    das = tuple(da) if isinstance(da, (tuple, list)) else (da, da, da)
    dx = torch.empty(N, 9, C, device=dev, dtype=torch.float32)
    drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    dD = torch.empty(num_out, 81, device=dev, dtype=torch.float32)
    for side, first in ((1, True), (0, False)):
        p, ei = (csr[2], csr[3]) if side == 1 else (csr[0], csr[1])
        _node_geo_kernel[(N,)](x, d, *das, radial, tab, orig, p, ei, dx, drad, dD,
                               SIDE=side, FIRST=first, DA_L=da_layout, R_L=r_layout, BE=be, PREC=prec, NST=nst,
                               num_warps=nw)
    return dx, dD, drad
