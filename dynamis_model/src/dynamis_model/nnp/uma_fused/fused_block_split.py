"""FusedEdgeBlock with the round-2 SPLIT backward (contract v2: needs only saved zp / g):

    S0  Wt[n] = dOut[n] . V per node (cuBLAS)            split_s1.s0_wt
    S1  dz / dh / dDinv per edge (generated CUDA)         split_s1_cu.s1_cu
    S2  da = dh . W (3 cuBLAS FP16 GEMMs, fp32 accumulation)
    S3  dx, dD, dradial node-parallel (generated CUDA)    node_geo_cu.node_geo_cu

Same forward (fused CuTe kernel) and same outputs / autograd contract as FusedEdgeBlock.
Deterministic (fixed reduction orders, no atomics).
"""
import torch

from dynamis_model.nnp.uma_fused.fused_block import FusedEdgeBlock, _fwd_impl
from dynamis_model.nnp.uma_fused.node_bwd import build_csr
from dynamis_model.nnp.uma_fused.node_geo_cu import node_geo_cu
from dynamis_model.nnp.uma_fused.split_s1 import S1Weights
from dynamis_model.nnp.uma_fused.split_s1_cu import s1_cu


class FusedEdgeBlockSplit(FusedEdgeBlock):
    def __init__(self, w, device="cuda"):
        super().__init__(w, device)
        dev = self.device
        self.s1w = S1Weights(w, dev)
        self.W16 = [w.W0.to(dev).half().contiguous(), w.W1.to(dev).half().contiguous(), w.W2.to(dev).half().contiguous()]
        # kern: S1-mma writes dh with permuted columns (8 B stores) when the S2 weights are permuted to match
        from dynamis_model.nnp.uma_fused import split_s1_cu, split_s1_mma
        if split_s1_cu.S1_IMPL == "mma" and split_s1_mma.DHP_ENV != "0":
            self.s1w.dh_perm = True
            self.W16 = split_s1_mma.dh_perm_weights(self.W16)

    def apply(self, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
        return _SplitFn.apply(x, wigner, wigner_inv_env, radial, self, edge_index, graph)


def _bwd_split(blk, state, dOut):
    g, (sz, sg, _sv), x = state["g"], state["save"], state["x"]
    dev = blk.device
    Ep = g["slot"].numel()
    ws, wis, rs, E = state["shapes"]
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
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flag
    r = g["r"]
    dx, dD, drad = node_geo_cu(x.float().contiguous(), g["d"], da, r.contiguous(), topo["csr"], orig, E,
                               1 if r.dim() == 4 else 0)
    return dx.to(x.dtype), dD.view(ws), ddinv.view(wis), drad.view(rs)


class _SplitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wigner, wigner_inv_env, radial, blk, edge_index, graph):
        out, ctx.state = _fwd_impl(blk, x, edge_index, wigner, wigner_inv_env, radial, graph)
        ctx.blk = blk
        return out

    @staticmethod
    def backward(ctx, dOut):
        return _bwd_split(ctx.blk, ctx.state, dOut) + (None, None, None)


# torch.library custom-op path (fused_block.uma_edge_block_bwd dispatches on this hook)
FusedEdgeBlockSplit.bwd_impl = staticmethod(_bwd_split)
