"""Hand-written backward of one UMA-s edge-wise block (packed m-block form).

This is the math the fused backward kernel will implement; it mirrors
``reference.edge_block_reference`` step by step and is checked against
torch.autograd (benchmarks/uma_fused/test_reference_bwd.py).

Given dOut [N, 9, C] (gradient w.r.t. the block's node messages) it returns the
gradients needed for forces (weights are frozen):

    dx      [N, 9, C]   node features (both the src and the tgt side)
    dD      [E, 9, 9]   Wigner rotation (block-diagonal entries are the meaningful ones)
    dDinv   [E, 9, 9]   envelope * inverse Wigner
    dradial [E, 6*2C]   per-layer radial weights

Per edge (forward recomputed from x, D, radial):
  a = radial * perm(D x[src] | D x[tgt])            -> h = a W^T (+b0)       conv1
  z = [SiLU(s0_M0), s0_M1..M2 * g, h1 * g, h2 * g]  with g = sigmoid(gate)  gate
  v = z V^T (+c0)                                                           conv2
  out[tgt] += Dinv_env . unperm(v)                                          rotate back + scatter
Backward:
  d_out_e = dOut[tgt];  dDinv = d_out_e v_L^T;  dv_L = Dinv^T d_out_e;  dv_M = dv_L[M_PERM]
  dz = dv V;  dzp = dz * act';  dgate = sum_rows(dz * zp) * g (1 - g)
  da = dh W  (dh = [dgate | dzp])
  dy = da * radial;  dradial += da * y  (rows sharing a radial block add up)
  d(Dx)_L = unperm(dy);  dD += d(Dx) x^T;  dx[node] += D^T d(Dx)
"""

import torch

from dynamis_model.nnp.uma_fused.reference import (
    GATE_IDX, L_FROM_M, M_PERM, RAD_ROW, EdgeBlockWeights,
)


def edge_block_backward_reference(x, edge_index, D, Dinv_env, radial, w: EdgeBlockWeights, dOut):
    src, tgt = edge_index[0], edge_index[1]
    E, C, H = src.numel(), x.shape[2], w.H
    # ---------------- forward recompute ----------------
    xs, xt = x[src], x[tgt]
    ys, yt = torch.bmm(D, xs), torch.bmm(D, xt)
    y = torch.cat((ys, yt), dim=2)[:, list(M_PERM)]          # [E, 9(M), 2C]
    r = radial.view(E, 6, 2 * C)[:, list(RAD_ROW)]           # [E, 9(M), 2C]
    a = y * r
    a0, a1, a2 = a[:, 0:3].reshape(E, -1), a[:, 3:7].reshape(E, -1), a[:, 7:9].reshape(E, -1)
    h0 = a0 @ w.W0.T + w.b0
    gate, s0 = h0[:, : 2 * H], h0[:, 2 * H:]
    h1, h2 = a1 @ w.W1.T, a2 @ w.W2.T
    zp = torch.cat((s0.view(E, 3, H), h1.view(E, 4, H), h2.view(E, 2, H)), dim=1)  # pre-activation
    sg = torch.sigmoid(gate).view(E, 2, H)
    g = sg[:, list(GATE_IDX)]                                # [E, 8, H]
    z = torch.cat((torch.nn.functional.silu(zp[:, :1]), zp[:, 1:] * g), dim=1)
    g0 = z[:, 0:3].reshape(E, -1) @ w.V0.T + w.c0
    g1 = z[:, 3:7].reshape(E, -1) @ w.V1.T
    g2 = z[:, 7:9].reshape(E, -1) @ w.V2.T
    vM = torch.cat((g0.view(E, 3, C), g1.view(E, 4, C), g2.view(E, 2, C)), dim=1)
    vL = vM[:, list(L_FROM_M)]

    # ---------------- backward ----------------
    d_out_e = dOut[tgt]                                      # gather (dual of the scatter)
    dDinv = torch.bmm(d_out_e, vL.transpose(1, 2))           # [E, 9, 9]
    dvL = torch.bmm(Dinv_env.transpose(1, 2), d_out_e)
    dvM = dvL[:, list(M_PERM)]
    dz = torch.cat(((dvM[:, 0:3].reshape(E, -1) @ w.V0).view(E, 3, H),
                    (dvM[:, 3:7].reshape(E, -1) @ w.V1).view(E, 4, H),
                    (dvM[:, 7:9].reshape(E, -1) @ w.V2).view(E, 2, H)), dim=1)
    s = torch.sigmoid(zp[:, :1])
    dzp0 = dz[:, :1] * (s * (1 + zp[:, :1] * (1 - s)))       # SiLU'
    dzp_rest = dz[:, 1:] * g
    dg = dz[:, 1:] * zp[:, 1:]                               # [E, 8, H] -> gate slots
    dsg = torch.zeros_like(sg).index_add_(1, torch.tensor(GATE_IDX, device=x.device), dg)
    dgate = (dsg * sg * (1 - sg)).reshape(E, -1)
    dzp = torch.cat((dzp0, dzp_rest), dim=1)
    dh0 = torch.cat((dgate, dzp[:, 0:3].reshape(E, -1)), dim=1)
    da = torch.cat(((dh0 @ w.W0).view(E, 3, 2 * C),
                    (dzp[:, 3:7].reshape(E, -1) @ w.W1).view(E, 4, 2 * C),
                    (dzp[:, 7:9].reshape(E, -1) @ w.W2).view(E, 2, 2 * C)), dim=1)
    dy = da * r
    dr_rows = da * y
    dradial = torch.zeros(E, 6, 2 * C, dtype=x.dtype, device=x.device)
    dradial.index_add_(1, torch.tensor(RAD_ROW, device=x.device), dr_rows)
    dyL = dy[:, list(L_FROM_M)]
    dys, dyt = dyL[..., :C], dyL[..., C:]
    dD = torch.bmm(dys, xs.transpose(1, 2)) + torch.bmm(dyt, xt.transpose(1, 2))
    dx = torch.zeros_like(x)
    dx.index_add_(0, src, torch.bmm(D.transpose(1, 2), dys))
    dx.index_add_(0, tgt, torch.bmm(D.transpose(1, 2), dyt))
    return dx, dD, dDinv, dradial.view(E, -1)


def edge_block_backward_saved(x, src, tgt, D, Dinv_env, radial, w: EdgeBlockWeights, dOut, zp, sg, vM):
    """Backward from the activations saved by the fused forward (no conv1/conv2 recompute).

    zp [E, 9*H] pre-activations, sg [E, 2*H] sigmoid gate, vM [E, 9*C] conv2 output
    (M-row order, incl. bias) -- all in the same edge order as src/tgt/D/Dinv_env/radial
    (e.g. the packed tile order; padding edges must have D = Dinv_env = radial = 0).
    Computed in the dtype of x (use fp32 + TF32 for speed). Same outputs as
    edge_block_backward_reference.
    """
    E, C, H, dt = src.numel(), x.shape[2], w.H, x.dtype
    zp, sg, vM = zp.to(dt).view(E, 9, H), sg.to(dt).view(E, 2, H), vM.to(dt).view(E, 9, C)
    D, Dinv_env = D.view(E, 9, 9).to(dt), Dinv_env.view(E, 9, 9).to(dt)
    mperm, lfrom = list(M_PERM), list(L_FROM_M)
    d_out_e = dOut[tgt]
    dDinv = torch.bmm(d_out_e, vM[:, lfrom].transpose(1, 2))
    dvM = torch.bmm(Dinv_env.transpose(1, 2), d_out_e)[:, mperm]
    dz = torch.cat(((dvM[:, 0:3].reshape(E, -1) @ w.V0).view(E, 3, H),
                    (dvM[:, 3:7].reshape(E, -1) @ w.V1).view(E, 4, H),
                    (dvM[:, 7:9].reshape(E, -1) @ w.V2).view(E, 2, H)), dim=1)
    g = sg[:, list(GATE_IDX)]
    s = torch.sigmoid(zp[:, :1])
    dzp = torch.cat((dz[:, :1] * (s * (1 + zp[:, :1] * (1 - s))), dz[:, 1:] * g), dim=1)
    dg = dz[:, 1:] * zp[:, 1:]
    dsg = torch.zeros_like(sg).index_add_(1, torch.tensor(GATE_IDX, device=x.device), dg)
    dgate = (dsg * sg * (1 - sg)).reshape(E, -1)
    dh0 = torch.cat((dgate, dzp[:, 0:3].reshape(E, -1)), dim=1)
    da = torch.cat(((dh0 @ w.W0).view(E, 3, 2 * C),
                    (dzp[:, 3:7].reshape(E, -1) @ w.W1).view(E, 4, 2 * C),
                    (dzp[:, 7:9].reshape(E, -1) @ w.W2).view(E, 2, 2 * C)), dim=1)
    xs, xt = x[src], x[tgt]
    y = torch.cat((torch.bmm(D, xs), torch.bmm(D, xt)), dim=2)[:, mperm]
    r = radial.to(dt).view(E, 6, 2 * C)[:, list(RAD_ROW)]
    dradial = torch.zeros(E, 6, 2 * C, dtype=dt, device=x.device)
    dradial.index_add_(1, torch.tensor(RAD_ROW, device=x.device), da * y)
    dyL = (da * r)[:, lfrom]
    dys, dyt = dyL[..., :C], dyL[..., C:]
    dD = torch.bmm(dys, xs.transpose(1, 2)) + torch.bmm(dyt, xt.transpose(1, 2))
    dx = torch.zeros_like(x)
    dx.index_add_(0, src, torch.bmm(D.transpose(1, 2), dys))
    dx.index_add_(0, tgt, torch.bmm(D.transpose(1, 2), dyt))
    return dx, dD, dDinv, dradial.view(E, -1)
