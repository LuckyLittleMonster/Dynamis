"""Node-side part of the UMA-s edge-block backward (Triton), after cute_block_bwd_da.

One program per node n; x[n] is loaded once. For the node's edges as source (side 0) and
as target (side 1), in a fixed (CSR, stable-sorted) order:

    y_L    = sum_j D[e, L, j] x[n, j, :]                 (block-diagonal D, fp32 dot)
    dy_L   = da[e, L, side, :] * radial[e, rr(L), side, :]
    dradial[e, rr, side, :] = sum_{L: rr(L) = rr} da_L * y_L
    dD_side[e, L, j]        = sum_c dy_L[c] x[n, j, c]     (block-diagonal entries)
    dDinv[e, i, L]          = sum_c dOut[n, i, c] v_L[e, c] (side 1 only; saved conv2 output v)
    dx[n, j, :]            += sum_L D[e, L, j] dy_L        (accumulated in registers)

Every edge side is written by exactly one program and dx is accumulated in a fixed order
-> deterministic, no atomics. dD = dDp.sum(1).
"""

import torch
import triton
import triton.language as tl

from dynamis_model.nnp.uma_fused.reference import L_FROM_M, RAD_ROW

DA_COLS = 9 * 256


@triton.jit
def _node_bwd_kernel(x_ptr, d_ptr, da_ptr, r_ptr, rr_ptr, lb_ptr, orig_ptr,
                     ptr0, eidx0, ptr1, eidx1,
                     dx_ptr, drad_ptr, ddp_ptr, C: tl.constexpr, CB: tl.constexpr, NCB: tl.constexpr, PREC: tl.constexpr, NST: tl.constexpr):
    n = tl.program_id(0)
    cb = tl.program_id(1)                                        # channel block
    jj = tl.arange(0, 16)
    cc = cb * CB + tl.arange(0, CB)
    rowm = jj[:, None] < 9
    x_n = tl.load(x_ptr + n * 9 * C + jj[:, None] * C + cc[None, :], mask=rowm, other=0.0).to(tl.float32)
    rrv = tl.load(rr_ptr + jj)                                   # radial row per L (pad 15)
    lbv = tl.load(lb_ptr + jj)                                   # l-block id per index (pad -1)
    S = ((jj[:, None] == rrv[None, :]) & (jj[None, :] < 9)).to(tl.float32)        # [rr, L]
    BD = (lbv[:, None] == lbv[None, :]) & (jj[:, None] < 9) & (jj[None, :] < 9)  # block-diag mask
    dmask = (jj[:, None] < 9) & (jj[None, :] < 9)
    acc = tl.zeros((16, CB), dtype=tl.float32)
    d_inv = jj[:, None] * 9 + jj[None, :]                        # loop-invariant offset tiles (int32)
    ddp_inv = cb * 81 + d_inv
    for side in tl.static_range(2):
        pp = ptr0 if side == 0 else ptr1
        ep = eidx0 if side == 0 else eidx1
        start = tl.load(pp + n)
        end = tl.load(pp + n + 1)
        col = jj[:, None] * 256 + side * 128 + cc[None, :]
        # tile-blocked edge interleave (see cute_block_fwd.ilv): (E/128, cols/16, 128, 16)
        da_inv = (col // 16) * 2048 + col % 16
        r_inv = rrv[:, None] * 256 + side * 128 + cc[None, :]
        drad_inv = col                                           # dradial row q uses the same layout (q < 6)
        ddp_side = ddp_inv + side * NCB * 81
        for k in tl.range(start, end, num_stages=NST):
            e = tl.load(ep + k).to(tl.int64)
            eo = tl.load(orig_ptr + e).to(tl.int64)             # output row (original edge order)
            De = tl.load(d_ptr + e * 81 + d_inv, mask=dmask, other=0.0)
            da = tl.load(da_ptr + ((e // 128) * (128 * 2304) + (e % 128) * 16) + da_inv,
                         mask=rowm, other=0.0).to(tl.float32)
            r = tl.load(r_ptr + e * 1536 + r_inv, mask=rowm, other=0.0).to(tl.float32)
            y = tl.dot(De, x_n, input_precision=PREC)
            dy = da * r
            drad = tl.dot(S, da * y, input_precision=PREC)
            tl.store(drad_ptr + eo * 1536 + drad_inv, drad, mask=jj[:, None] < 6)
            dDs = tl.dot(dy, tl.trans(x_n), input_precision=PREC)
            tl.store(ddp_ptr + eo * (2 * NCB * 81) + ddp_side, dDs, mask=BD)
            acc += tl.dot(tl.trans(De), dy, input_precision=PREC)
    tl.store(dx_ptr + n * 9 * C + jj[:, None] * C + cc[None, :], acc, mask=rowm)


@triton.jit
def _dinv_kernel(dout_ptr, v_ptr, lfm_ptr, lb_ptr, orig_ptr, ptr1, eidx1, ddinv_ptr,
                 C: tl.constexpr, PREC: tl.constexpr, NST: tl.constexpr):
    """dDinv[e, i, L] = <dOut[tgt, i, :], v_L[e, :]> for the edges of target node n"""
    n = tl.program_id(0)
    jj = tl.arange(0, 16)
    cc = tl.arange(0, C)
    rowm = jj[:, None] < 9
    dmask = (jj[:, None] < 9) & (jj[None, :] < 9)
    lbv = tl.load(lb_ptr + jj)
    BD = (lbv[:, None] == lbv[None, :]) & dmask
    lfm = tl.load(lfm_ptr + jj)
    dout_n = tl.load(dout_ptr + n * 9 * C + jj[:, None] * C + cc[None, :], mask=rowm, other=0.0)
    start = tl.load(ptr1 + n)
    end = tl.load(ptr1 + n + 1)
    for k in tl.range(start, end, num_stages=NST):
        e = tl.load(eidx1 + k).to(tl.int64)
        eo = tl.load(orig_ptr + e).to(tl.int64)
        vL = tl.load(v_ptr + e * 9 * C + lfm[:, None] * C + cc[None, :], mask=rowm, other=0.0).to(tl.float32)
        dDi = tl.dot(dout_n, tl.trans(vL), input_precision=PREC)
        tl.store(ddinv_ptr + eo * 81 + jj[:, None] * 9 + jj[None, :], tl.where(BD, dDi, 0.0), mask=dmask)


def build_csr(src, tgt, valid, num_nodes):
    """per-side CSR over the packed edges (stable: edges of a node keep the packed order)"""
    idx = torch.nonzero(valid).flatten()
    out = []
    for nodes in (src, tgt):
        nv = nodes[idx].long()
        order = torch.argsort(nv, stable=True)
        cnt = torch.bincount(nv, minlength=num_nodes)
        ptr = torch.zeros(num_nodes + 1, dtype=torch.int64, device=src.device)
        ptr[1:] = torch.cumsum(cnt, 0)
        out += [ptr.to(torch.int32).contiguous(), idx[order].to(torch.int32).contiguous()]
    return out


_TABLES = {}


def node_bwd_tables(dev):
    if dev not in _TABLES:
        rr = [RAD_ROW[L_FROM_M[L]] for L in range(9)] + [15] * 7
        lb = [0, 1, 1, 1, 2, 2, 2, 2, 2] + [-1] * 7
        _TABLES[dev] = (torch.tensor(rr, dtype=torch.int32, device=dev),
                        torch.tensor(lb, dtype=torch.int32, device=dev),
                        torch.tensor(list(L_FROM_M) + [0] * 7, dtype=torch.int32, device=dev))


def node_bwd(x, d, da, radial, csr, dout, save_v, orig=None, num_out=None, prec="tf32", nst=3, nw=1, cb=64):
    """x [N, 9, C] fp32/fp16, d [Ep, 81] fp32, da (Ep/128, 144, 128, 16) fp16, radial [Ep, 1536] fp16,
    csr = build_csr(...), dout [N, 9, C] fp32, save_v [Ep, 9*C] fp16 (forward conv2 output, M-row order).
    Returns dx [N, 9, C], dradial [Eo, 1536], dDp [Eo, 2*C/cb, 81] (dD = sum over dim 1), dDinv [Eo, 81]; fp32.
    Per-edge outputs are written in packed order (Eo = Ep) or, with orig = packed -> original
    edge index (int32, -1 for padding) and num_out = E, directly in the original edge order.
    Only rows of real edges and block-diagonal dD / dDinv entries are written."""
    dev = x.device
    node_bwd_tables(dev)
    rr_t, lb_t, lfm_t = _TABLES[dev]
    N, _, C = x.shape
    Ep = d.shape[0]
    if orig is None:
        orig = torch.arange(Ep, device=dev, dtype=torch.int32)
    Ep = num_out if num_out is not None else Ep
    dx = torch.empty(N, 9, C, device=dev, dtype=torch.float32)
    drad = torch.empty(Ep, 1536, device=dev, dtype=torch.float32)  # padding rows stay unset
    ncb = C // cb
    ddp = torch.empty(Ep, 2 * ncb, 81, device=dev, dtype=torch.float32)  # only block-diag entries
    ddinv = torch.empty(Ep, 81, device=dev, dtype=torch.float32)         # of valid edges are set
    _node_bwd_kernel[(N, ncb)](x.contiguous(), d, da, radial, rr_t, lb_t, orig,
                               *csr, dx, drad, ddp, C=C, CB=cb, NCB=ncb, PREC=prec, NST=nst, num_warps=nw)
    _dinv_kernel[(N,)](dout.contiguous(), save_v, lfm_t, lb_t, orig, csr[2], csr[3], ddinv, C=C, PREC=prec, NST=nst,
                       num_warps=nw)
    return dx, drad, ddp, ddinv
