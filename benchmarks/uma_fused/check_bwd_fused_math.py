"""fp64 check of the math the fused backward (contract v2: no saved v) relies on.

    python benchmarks/uma_fused/check_bwd_fused_math.py --capture $UMA_CAP2K --layer 1

Verifies against reference_bwd.edge_block_backward_reference (fp64):
 1. dDinv without v:  (a) recompute v_R = z_m V_m[R]^T (+c0) from z = act(zp)*g, dot with dOut[tgt]
                      (b) per-node products Wt[n,i,R,:] = dOut[n,i,:] V_m[R]  ->  dDinv = z_m . Wt + dOut.c0
    only block-diagonal (i, L) pairs (35 per edge) are formed.
 2. dz via per-node products: dz_m[e] = sum_{(i,R) blockdiag} Dinv[e,i,L(R)] Wt[tgt,i,R]  (no dv rotation)
 3. dx split: src side = per-edge D^T dys + CSR segment sum; tgt side = per-128-tile node-aligned
    reduction (coef = D, the forward's reduction MMA with Dinv -> D), tiles processed as two
    64-edge halves accumulating into one per-tile node accumulator.
 4. M-row-chunked da accumulation (dh chunk of 128 cols at a time, m0 block last) == block GEMM.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.reference_bwd import edge_block_backward_reference  # noqa: E402

LB = (0, 1, 1, 1, 2, 2, 2, 2, 2)           # l of L-index
LBLK = {0: [0], 1: [1, 2, 3], 2: [4, 5, 6, 7, 8]}
BLOCKS = ((0, (0, 1, 2)), (1, (3, 4, 5, 6)), (2, (7, 8)))   # m-block -> M-rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(a.capture, "graph.pt"))
    L = torch.load(os.path.join(a.capture, f"layer{a.layer}.pt"))
    ei = g["edge_index"].to(dev)
    D, Di, rad = g["wigner"].to(dev).double(), g["wigner_inv_env"].to(dev).double(), L["radial"].to(dev).double()
    if a.max_edges:
        n = a.max_edges
        ei, D, Di, rad = ei[:, :n], D[:n], Di[:n], rad[:n]
    D, Di = D.view(-1, 9, 9), Di.view(-1, 9, 9)
    x = L["x"].to(dev).double()
    H, C = L["H"], L["C"]
    w = R.EdgeBlockWeights(H=H, C=C, **{k: v.to(dev) for k, v in L["weights"].items()}).to(torch.float64)
    E, N = ei.shape[1], x.shape[0]
    src, tgt = ei[0], ei[1]
    torch.manual_seed(0)
    dOut = torch.randn(N, 9, C, device=dev, dtype=torch.float64)
    rdx, rdD, rdDinv, rdrad = edge_block_backward_reference(x, ei, D, Di, rad, w, dOut)
    rel = lambda p, q: ((p - q).norm() / q.norm()).item()  # noqa: E731
    bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
    for lo, hi in ((0, 1), (1, 4), (4, 9)):
        bd[lo:hi, lo:hi] = True

    # forward recompute of what the forward saves (zp, g) -- contract v2
    a0, a1, a2 = R.rotate_pack(x, src, tgt, D, rad)
    h0 = a0 @ w.W0.T + w.b0
    zp = torch.cat((h0[:, 2 * H:].view(E, 3, H), (a1 @ w.W1.T).view(E, 4, H), (a2 @ w.W2.T).view(E, 2, H)), 1)
    sg = torch.sigmoid(h0[:, :2 * H]).view(E, 2, H)
    gg = sg[:, list(R.GATE_IDX)]
    z = torch.cat((torch.nn.functional.silu(zp[:, :1]), zp[:, 1:] * gg), 1)      # [E, 9(M), H]
    Vm = {0: w.V0, 1: w.V1, 2: w.V2}
    dO = dOut[tgt]                                                                   # [E, 9, C]

    # 1a / 1b: dDinv without v
    dd_a = torch.zeros(E, 9, 9, dtype=torch.float64, device=dev)
    dd_b = torch.zeros_like(dd_a)
    dz_b = torch.zeros(E, 9, H, dtype=torch.float64, device=dev)
    for m, rows in BLOCKS:
        zm = z[:, rows[0]:rows[-1] + 1].reshape(E, -1)                               # [E, K_m]
        for r, Rr in enumerate(rows):
            Lr = R.M_PERM[Rr]
            Vr = Vm[m][r * C:(r + 1) * C]                                           # [C, K_m]
            cr = w.c0[r * C:(r + 1) * C] if m == 0 else torch.zeros(C, dtype=torch.float64, device=dev)
            vR = zm @ Vr.T + cr                                                     # (a) recompute
            Wt = torch.einsum("nic,ck->nik", dOut, Vr)                              # (b) per node [N, 9, K_m]
            for i in LBLK[LB[Lr]]:
                dd_a[:, i, Lr] = (dO[:, i] * vR).sum(-1)
                dd_b[:, i, Lr] = (zm * Wt[tgt, i]).sum(-1) + dO[:, i] @ cr
                # 2: dz from the same products, coefficient Dinv[e, i, L(R)]
                dz_b[:, rows[0]:rows[-1] + 1] += (Di[:, i, Lr, None] * Wt[tgt, i]).view(E, len(rows), H)
    print(f"1a dDinv via recomputed v     rel vs ref: {rel(dd_a[:, bd], rdDinv[:, bd]):.2e}")
    print(f"1b dDinv via z . Wt[tgt]      rel vs ref: {rel(dd_b[:, bd], rdDinv[:, bd]):.2e}")
    dvM = torch.bmm(Di.transpose(1, 2), dO)[:, list(R.M_PERM)]
    dz = torch.cat(((dvM[:, 0:3].reshape(E, -1) @ w.V0).view(E, 3, H), (dvM[:, 3:7].reshape(E, -1) @ w.V1).view(E, 4, H),
                    (dvM[:, 7:9].reshape(E, -1) @ w.V2).view(E, 2, H)), 1)
    print(f"2  dz via Dinv . Wt[tgt]       rel vs dv.V: {rel(dz_b, dz):.2e}")

    # dh (contract-v2 epilogue math)
    s = torch.sigmoid(zp[:, :1])
    dzp = torch.cat((dz[:, :1] * (s * (1 + zp[:, :1] * (1 - s))), dz[:, 1:] * gg), 1)
    dsg = torch.zeros_like(sg).index_add_(1, torch.tensor(R.GATE_IDX, device=dev), dz[:, 1:] * zp[:, 1:])
    dgate = (dsg * sg * (1 - sg)).reshape(E, -1)
    # 4: K-chunked da, m2 -> m1 -> m0 (dgate chunks last, after all dz rows)
    Wm = {0: w.W0, 1: w.W1, 2: w.W2}
    da = torch.zeros(E, 9, 2 * C, dtype=torch.float64, device=dev)
    for m, rows in (BLOCKS[2], BLOCKS[1], BLOCKS[0]):
        chunks = [(dzp[:, Rr], (Rr - rows[0]) * H + (2 * H if m == 0 else 0)) for Rr in rows]
        if m == 0:
            chunks += [(dgate[:, :H], 0), (dgate[:, H:], H)]
        for r, Rr in enumerate(rows):
            acc = torch.zeros(E, 2 * C, dtype=torch.float64, device=dev)
            for dh_c, k0 in chunks:
                acc += dh_c @ Wm[m][k0:k0 + H, r * 2 * C:(r + 1) * 2 * C]
            da[:, Rr] = acc
    # geometry
    y = torch.cat((torch.bmm(D, x[src]), torch.bmm(D, x[tgt])), 2)[:, list(R.M_PERM)]
    rr = rad.view(E, 6, 2 * C)[:, list(R.RAD_ROW)]
    drad = torch.zeros(E, 6, 2 * C, dtype=torch.float64, device=dev).index_add_(1, torch.tensor(R.RAD_ROW, device=dev), da * y)
    dyL = (da * rr)[:, list(R.L_FROM_M)]
    dys, dyt = dyL[..., :C], dyL[..., C:]
    dDk = torch.bmm(dys, x[src].transpose(1, 2)) + torch.bmm(dyt, x[tgt].transpose(1, 2))
    print(f"4  dradial (chunked da)        rel vs ref: {rel(drad.view(E, -1), rdrad):.2e}")
    print(f"4  dD block-diag               rel vs ref: {rel(dDk[:, bd], rdD[:, bd]):.2e}")
    # 3: dx = src CSR segment sum of per-edge D^T dys + tgt per-tile reduction
    from test_block_fwd import node_tiles_packed
    perm, slot, tnodes = node_tiles_packed(tgt)
    perm, slot, tnodes = perm.to(dev), slot.to(dev), tnodes.to(dev)
    Ep = perm.numel()
    valid = perm >= 0
    pc = perm.clamp_min(0)
    ux = torch.bmm(D.transpose(1, 2), dys)                       # per-edge src-side rows (leave the chip)
    order = torch.argsort(src, stable=True)
    ptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
    ptr[1:] = torch.cumsum(torch.bincount(src, minlength=N), 0)
    dx_src = torch.zeros_like(x)
    cs = torch.cat((torch.zeros(1, 9, C, dtype=torch.float64, device=dev), torch.cumsum(ux[order], 0)))
    dx_src = cs[ptr[1:]] - cs[ptr[:-1]]
    # tgt side per tile: Y[(slot, j), c] = sum_e coef[(slot, j), (e, L)] dyt[e, L, c], coef = D[e, L, j]
    ntile = Ep // 128
    dyt_p = torch.where(valid[:, None, None], dyt[pc], 0.0).view(ntile, 2, 64, 9, C)
    Dp = torch.where(valid[:, None, None], D[pc], 0.0).view(ntile, 2, 64, 9, 9)
    sl = slot.view(ntile, 2, 64).long()
    Ytile = torch.zeros(ntile, 7, 9, C, dtype=torch.float64, device=dev)
    for h in range(2):                                            # two 64-edge halves, same accumulator
        oh = torch.nn.functional.one_hot(sl[:, h], 7).double()   # [T, 64, 7]
        Ytile += torch.einsum("tes,telj,telc->tsjc", oh, Dp[:, h], dyt_p[:, h])
    dx_tgt = torch.zeros_like(x)
    tn = tnodes.view(ntile, -1)[:, :7].long()
    m = tn >= 0
    dx_tgt[tn[m]] = Ytile[m]                                     # every node lives in exactly one tile
    print(f"3  dx (src CSR + tgt tiles)    rel vs ref: {rel(dx_src + dx_tgt, rdx):.2e}")
    print(f"   tiles {ntile}, nodes per tile max {int(m.sum(1).max())}, fill {valid.float().mean():.3f}")


if __name__ == "__main__":
    main()
