"""RADIAL-FOLD S3 (NOTES_RAD.md): the optimised node_geo_cu kernel (cp.async prefetch, split mode) generated with
rad16=True -> dradial stored FP16 in PACKED row order [Ep, 1536] (row e, not orig[e]) for the folded dh GEMM
(fused_block_rad.dh_gemm); no fp32 [E, 1536] write. Merge (int2, NOTES_MERGE.md): this used to be a full copy of the
OLD node_geo_cu.py with the epilogue diff; it is now an option of node_geo_cu._gen."""
from dynamis_model.nnp.uma_fused.node_geo_cu import node_geo_cu


def node_geo_cu_rad(x, d, da, radial, csr, orig, num_out, r_layout=0):
    """as node_geo_cu.node_geo_cu, but returns drad FP16 [Ep, 1536] in PACKED row order (rows of padding slots unset)"""
    return node_geo_cu(x, d, da, radial, csr, orig, num_out, r_layout, rad16=True)
