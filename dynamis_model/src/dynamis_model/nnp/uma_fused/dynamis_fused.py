"""Dynamis integration of the fused UMA-s edge blocks (NOTES_INTEG_A.md).

    model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", fused=True)   # or env DYNAMIS_UMA_FUSED=1

UMAModel calls, in this order:
  * ``fused_inference_settings(settings)`` in __init__ (TF32, merged MOLE, no activation checkpointing),
  * ``enable_fused(backbone)`` once, in predict() right after fairchem's _lazy_init (the MOLE merge builds a new
    backbone instance) and before the first (compiled) forward,
  * ``new_topology()`` in every __call__ right after it rebuilds the neighbour list (radius_graph_pbc_cuda).

What enable_fused patches (per instance, in place; works on fairchem's eSCNMDBackbone and Dynamis'
DistributedESCNMDBackbone):
  * blocks[i].edge_wise.forward -> FusedEdgeBlockRad (radial fc3 folded into the op; RAD_FOLD=0 -> FusedEdgeBlockV3)
    in CUDA-graph capacity mode ("cap": GPU tile packing into fixed-capacity buffers, one cute.compile + one graph
    capture per capacity, no recompile / recapture when the neighbour list changes within capacity);
  * the unified radial MLP returns the last hidden h [E, 128] instead of the radial [E, 1536] (fold);
  * EdgeDegreeEmbedding -> fused Triton scatter, RMS-norm SH -> broadcast form, SpectralAtomwise gate -> 2-D GEMM.
Contract of the replaced edge-wise forward: x [N, 9, 128] fp32 (N may include ghost rows), edge_index [2, E] with
edge_index[1] = LOCAL row of x of the target, edges grouped by target (contiguous segments, any segment order);
returns [N, 9, 128] with zero rows for nodes that are no edge's target. scatter_target / node_offset / gp_ctx are
ignored (Dynamis' backbone passes edges already filtered to local targets).
"""
import dataclasses
import os

import torch

_EPOCH = [0]


def fused_inference_settings(settings):
    """the settings the fused path is validated with: TF32, merged MOLE, no activation checkpointing,
    external_graph_gen=True (the backbone uses the neighbour list built by UMAModel.__call__, which is grouped by
    target as the fused packer requires, instead of regenerating its own); compile kept as given"""
    return dataclasses.replace(settings, tf32=True, merge_mole=True, activation_checkpointing=False,
                               external_graph_gen=True)


def new_topology():
    """declare a new neighbour list (call after every rebuild of edge_index): the fused blocks re-pack their tile
    topology once (GPU, no host sync) and share it across the layers of the predict"""
    from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch
    _EPOCH[0] += 1
    set_topology_epoch(_EPOCH[0])
    return _EPOCH[0]


def enable_fused(backbone, *, rad_fold=None, cuda_graph="cap", ffn=None, norm=None, ede=None):
    """patch a (merged) UMA-s backbone in place; returns the list of fused block objects"""
    from dynamis_model.nnp.uma_fused.fairchem_patches import (
        patch_edge_degree_embedding, patch_rms_norm_sh, patch_spectral_atomwise, patch_unified_radial_hidden)
    from dynamis_model.nnp.uma_fused.reference import EdgeBlockWeights

    env = lambda k, d: os.environ.get(k, d) == "1"  # noqa: E731
    rad_fold = env("RAD_FOLD", "1") if rad_fold is None else rad_fold
    ffn = env("A_FFN", "1") if ffn is None else ffn
    norm = env("A_NORM", "1") if norm is None else norm
    ede = env("A_EDE", "1") if ede is None else ede
    if getattr(backbone, "_dynamis_fused", None) is not None:
        return backbone._dynamis_fused
    dev = next(backbone.parameters()).device
    assert dev.type == "cuda", "fused UMA path needs CUDA"
    assert backbone.lmax == 2 and backbone.mmax == 2 and backbone.sphere_channels == 128, "UMA-s only"
    if ede:
        assert patch_edge_degree_embedding(backbone.edge_degree_embedding), "EDE patch needs UMASFastGPUBackend"
    if norm:
        n_ok = sum(patch_rms_norm_sh(m) for m in [backbone.norm] + [b.norm_1 for b in backbone.blocks]
                   + [b.norm_2 for b in backbone.blocks])
        assert n_ok == 1 + 2 * len(backbone.blocks), n_ok
    um = backbone._unified_radial_mlp
    if rad_fold:
        from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad
        assert cuda_graph in (False, "cap")
        assert patch_unified_radial_hidden(um)
    else:
        from dynamis_model.nnp.uma_fused.fused_block_v3 import FusedEdgeBlockV3
    blocks = []
    for i, blk in enumerate(backbone.blocks):
        ew = blk.edge_wise
        w = EdgeBlockWeights.from_edgewise(ew)
        if rad_fold:
            fb = FusedEdgeBlockRad(w, um.fc3_weight[i], um.fc3_bias[i], dev, cuda_graph=cuda_graph)
        else:
            fb = FusedEdgeBlockV3(w, dev, cuda_graph=cuda_graph)

        use_op = bool(cuda_graph)   # cap mode supports only the custom-op path (eager and compiled)

        def fwd(x, x_edge, edge_index, wigner, wigner_inv_envelope, *a, _fb=fb, **k):
            # x_edge = this layer's radial (or its last hidden h with the fold); see module docstring
            if use_op or torch.compiler.is_compiling():
                return _fb.op(x, edge_index, wigner, wigner_inv_envelope, x_edge)
            return _fb.apply(x, edge_index, wigner, wigner_inv_envelope, x_edge)
        ew.forward = fwd
        if ffn:
            assert patch_spectral_atomwise(blk.atom_wise)
        blocks.append(fb)
    if os.environ.get("FP16_PARTS", "default") not in ("off", "none", "0"):   # default ON; fp16 agent (NOTES_FP16.md): 16-bit non-edge GEMMs + exact l=2 Wigner
        from dynamis_model.nnp.uma_fused.fp16_patches import apply_all
        print(f"fp16 patches: {apply_all(backbone)}", flush=True)
    backbone._dynamis_fused = blocks
    return blocks


# ------------------------------------------------------------------------------------------------ whole-call graph
class _UMAAdaptor:
    """the MLIPPredictUnit-like surface GraphedPredict needs, backed by Dynamis' UMAModel (its own _run_inference:
    Dynamis backbone + MaskedHeadWrapper energy/forces + ghost element references)"""

    def __init__(self, uma):
        self.uma = uma

    @property
    def device(self):
        return self.uma.device

    @property
    def inference_settings(self):
        return self.uma.predictor.inference_settings

    @property
    def model(self):
        return self.uma.predictor.model

    @property
    def lazy_model_intialized(self):
        return self.uma.predictor.lazy_model_intialized and self.uma._fused_applied

    def predict(self, data):
        return self.uma.predict(data)

    def _run_inference(self, data, undo_refs):
        return self.uma._run_inference(data, undo_refs)


def graphed_uma_call(uma, pad=None):
    """GraphedPredict (NOTES_HOST) over UMAModel's inference: one CUDA graph for the compiled forward + fused op +
    autograd forces + denorm; edges padded to E_cap = pad * E with zero-contribution self-loops, so a new neighbour
    list (every Dynamis step) is an in-place GPU re-pack + replay, re-capture only when E > E_cap or N changes.
    Returns a callable data -> {"energy": [1], "forces": [N, 3]} (graph-owned static tensors)."""
    from dynamis_model.nnp.uma_fused.graphed_predict import GraphedPredict, fast_clone
    from fairchem.core.units.mlip_unit.predict import _prepare_inference_gradients

    pad = float(os.environ.get("DYNAMIS_UMA_GRAPH_PAD", "1.01")) if pad is None else pad
    assert uma.predictor.inference_settings.compile, (
        "fused_graph needs the compiled model: eager fairchem copies host tensors (dataset embedding lookup) "
        "inside the forward, which a CUDA-graph capture rejects")

    class GraphedUMACall(GraphedPredict):
        def _make_key(self, data, E_eff, N_eff):
            # baked into the graph besides the shapes: the python-int num_local slicing (MaskedHeadWrapper, balance
            # channels, ghost element refs) and the exchanger buffers / index tensors, which initialize_buffers
            # re-allocates on every repartition / halo rebuild (UMAModel._buffers_epoch)
            return super()._make_key(data, E_eff, N_eff) + (
                int(data["num_local"]), getattr(uma, "_buffers_epoch", 0),
                tuple(getattr(e, "generation", 0) for e in uma.feature_exchangers))

        def _pad_nodes(self, data, N_nodes):
            # padding self-loops only on owned rows (every edge target is < num_local after the ghost-target filter):
            # never open target segments on halo-ghost rows
            nl = int(data["num_local"])
            return nl if 0 < nl < N_nodes else N_nodes

        def _body(self, static):
            p = self.pred
            d = fast_clone(static)
            _prepare_inference_gradients(p.model.module.backbone, d)
            preds = p._run_inference(d, True)
            ds = p.uma.dataset
            return {"energy": preds[f"{ds}_energy"], "forces": preds[f"{ds}_forces"]}

    agree = None
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        # the graph holds halo-exchange barriers and balance_channels all_reduces: a rank that re-captures executes
        # one eager predict (or capture + replay) while its peers replay -> all ranks must re-capture at the same
        # call (else a peer replays against a capturing rank: NCCL / symm-mem barrier mismatch or a hang)
        # CPU tensor -> gloo when the default group has a CPU backend (TorchDistEnv: "cuda:nccl,cpu:gloo"), else a
        # 1-int NCCL all_reduce (+ .item(); __call__ host-syncs before this point anyway)
        dev = "cpu" if "gloo" in str(dist.get_backend()) else torch.device("cuda", torch.cuda.current_device())

        def agree(need):
            t = torch.tensor([1 if need else 0], dtype=torch.int32, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            return bool(t.item())

    return GraphedUMACall(_UMAAdaptor(uma), pad=pad, agree=agree, warmup_recapture=1)
