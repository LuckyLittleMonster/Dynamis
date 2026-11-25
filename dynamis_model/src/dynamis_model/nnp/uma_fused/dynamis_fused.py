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
    if os.environ.get("DYNAMIS_DET_GATE", "1") == "1":
        # deterministic gate expansion (no atomics in the compiled backward; NOTES_DET.md)
        from dynamis_model.nnp.det_ops import patch_gate_activations
        patch_gate_activations(backbone)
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
                tuple(getattr(e, "generation", 0) for e in [uma.exchanger]))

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


# ------------------------------------------------------------------------------------------------ skin neighbour list
class SkinNeighborList:
    """Verlet (skin) neighbour list for the whole-call-graph path, W = 1 (NOTES_OVH.md).

    A candidate list with radius cutoff + skin is built with radius_graph_pbc_cuda only when some atom moved more than
    skin / 2 since the last build (minimum-image displacement) or the cell / atom count changed. Every call:
      * one small device reduction (max displacement, number of candidates inside the cutoff, cell changed) and ONE
        host read of 3 scalars (the only sync of the call),
      * a device-only compaction of the candidates inside the cutoff into a fixed-capacity list of E_cap edges,
        grouped by target in node order (each node: its kept edges in candidate order, then its padding self-loops);
        the E_cap - E padding edges are self-loops t -> t shifted by PAD_CELLS cells (envelope 0: exact zero
        contribution, same as graphed_predict.pad_edges), spread evenly over the nodes.
    Atoms wrapped into the box between builds are handled: the integer lattice shift of each atom since the build
    corrects the candidate cell offsets (vec = pos[s] - pos[t] + off @ cell stays the true pair vector).
    Dropped candidates (d >= cutoff) contribute exactly zero in the model (polynomial envelope = 0 beyond the cutoff),
    so the result equals the exact radius-cutoff list up to the edge order inside the tiles.
    Candidates live in fixed-capacity buffers (Ec_cap = 1.1 * Ec; dummy entries 0 -> 0 shifted by PAD_CELLS are never
    kept), so the per-call work has fixed shapes: `fast_call` replays it as a small CUDA graph ("prep graph": measure +
    compaction straight into the whole-call graph's static edge buffers + fused-op tile re-pack + one pinned D2H of
    the flags), then ONE sync, then the whole-call graph replay. Any rebuild / overflow -> the eager path.
    Returns (edge_index [2, E_cap], cell_offsets [E_cap, 3], E_cap, E); E_cap grows (pad * E) only when E > E_cap
    (-> the caller's graph re-captures)."""

    EC_HEADROOM = 1.10

    def __init__(self, cutoff, skin, pad=1.01):
        from dynamis_model.nnp.uma_fused.graphed_predict import PAD_CELLS
        self.cutoff, self.skin, self.pad, self.pad_cells = float(cutoff), float(skin), float(pad), PAD_CELLS
        self.cand = None
        self.E_cap = None
        self.Ec_cap = 0
        self.prep = None
        self.types0 = None
        self.stats = dict(calls=0, builds=0, grows=0, fast=0, fast_fallback=0, prep_captures=0)

    def _build(self, pos, cell, pbc):
        from dynamis_state import radius_graph_pbc_cuda
        with torch.no_grad():
            ei, off, _ = radius_graph_pbc_cuda(
                data=type("Data", (object,), {"pos": pos, "cell": cell, "natoms": [pos.shape[0]], "pbc": pbc})(),
                radius=self.cutoff + self.skin, max_num_neighbors_threshold=0, enforce_max_neighbors_strictly=False)
        N, Ec = pos.shape[0], ei.shape[1]
        dev = pos.device
        if self.cand is None or Ec > self.Ec_cap or N != self.N:
            self.Ec_cap = int(Ec * self.EC_HEADROOM) + 1
            self.cand = torch.zeros(2, self.Ec_cap, dtype=ei.dtype, device=dev)
            self.cand_off = torch.full((self.Ec_cap, 3), self.pad_cells, dtype=off.dtype, device=dev)
            self.first = torch.arange(self.Ec_cap, device=dev)
            self.pos0 = torch.empty_like(pos)
            self.cell0 = torch.empty_like(cell[0])
            self.cinv = torch.empty_like(cell[0])
            self.prep = None                       # new buffer addresses
        self.cand.zero_()
        self.cand[:, :Ec] = ei
        self.cand_off.fill_(self.pad_cells)
        self.cand_off[:Ec] = off
        t = ei[1]
        e = torch.arange(Ec, device=dev)
        first = torch.ones(Ec, dtype=torch.bool, device=dev)
        first[1:] = t[1:] != t[:-1]
        self.first.copy_(torch.arange(self.Ec_cap, device=dev))
        self.first[:Ec] = torch.cummax(torch.where(first, e, 0), 0)[0]   # first candidate of the target segment
        self.pos0.copy_(pos)
        self.cell0.copy_(cell[0])
        self.cinv.copy_(torch.linalg.inv(self.cell0.double()).to(pos.dtype))
        self.N = N
        self.stats["builds"] += 1

    def _measure_dev(self, pos, cell):
        s, t = self.cand
        disp = pos - self.pos0
        frac = disp @ self.cinv
        n = torch.round(frac)                         # integer lattice shift of each atom since the build (wraps)
        true = (frac - n) @ self.cell0
        dmax2 = (true * true).sum(1).max()
        off = self.cand_off - n[s] + n[t]
        vec = pos[s] - pos[t] + off @ self.cell0
        keep = (vec * vec).sum(1) < self.cutoff * self.cutoff
        cnt = keep.sum()
        chg = (cell[0] != self.cell0).any()
        return torch.stack([dmax2.double(), cnt.double(), chg.double()]), keep, off

    def __call__(self, pos, cell, pbc, types=None):
        self.stats["calls"] += 1
        self.types0 = None if types is None else types.detach().clone()   # atom types the eager call loads
        pos = pos.detach()
        with torch.no_grad():
            if self.cand is None or pos.shape[0] != self.N:
                self._build(pos, cell, pbc)
            f, keep, off = self._measure_dev(pos, cell)
            h = f.tolist()                            # the one host sync per call
            if h[0] > (0.5 * self.skin) ** 2 or h[2]:
                self._build(pos, cell, pbc)
                f, keep, off = self._measure_dev(pos, cell)
                h = f.tolist()
            E = int(h[1])
            if self.E_cap is None or E > self.E_cap:
                self.E_cap = int(E * self.pad) + 1
                self.stats["grows"] += 1
                self.prep = None
            return self._compact(keep, off, pos.shape[0]) + (self.E_cap, E)

    def _compact(self, keep, off, N, out_ei=None, out_off=None):
        s, t = self.cand
        dev = keep.device
        E_cap = self.E_cap
        k = keep.long()
        deg = torch.zeros(N, dtype=torch.long, device=dev).index_add_(0, t, k)
        P = E_cap - deg.sum()                                       # device scalar, >= 0 (checked by the caller)
        nodes = torch.arange(N, device=dev)
        pad = torch.div(P, N, rounding_mode="floor") + (nodes < torch.remainder(P, N)).long()
        seg = deg + pad
        end = torch.cumsum(seg, 0)
        start = end - seg
        ck = torch.cumsum(k, 0) - k
        r = ck - ck[self.first]                                     # rank among the kept edges of the same target
        dst = torch.where(keep, start[t] + r, E_cap).clamp_(max=E_cap)   # dropped (or E > E_cap) -> dump slot
        j = torch.arange(E_cap, device=dev)
        node_j = torch.searchsorted(end, j, right=True).clamp_(max=N - 1)   # node owning output slot j (padding)
        oe = torch.empty(2, E_cap + 1, dtype=self.cand.dtype, device=dev)
        oe[:, :E_cap] = node_j
        oe[:, dst] = self.cand
        oo = torch.full((E_cap + 1, 3), self.pad_cells, dtype=off.dtype, device=dev)
        oo[dst] = off
        if out_ei is None:
            return oe[:, :E_cap].contiguous(), oo[:E_cap]
        out_ei.copy_(oe[:, :E_cap])
        out_off.copy_(oo[:E_cap])
        return out_ei, out_off

    # ------------------------------------------------------------------ fast path: prep graph + whole-call replay
    def _prep_key(self, gp):
        from dynamis_model.nnp.uma_fused import fused_block_v3 as V3
        cs = next(iter(V3._CAP.values()), None)
        return (gp.ncapture, id(gp.graph), id(cs), cs and cs["gen"], self.E_cap, self.Ec_cap, id(self.cand))

    def fast_call(self, pos, cell, gp, pbc=None, types=None):
        """whole-call result dict (graph-owned) or None (-> caller runs the eager path). Requires a previous eager
        call that left gp with a graph at E_cap == self.E_cap."""
        from dynamis_model.nnp.uma_fused import fused_block_v3 as V3
        if (self.cand is None or gp.graph is None or gp.key is None or gp.E_cap != self.E_cap
                or pos.shape[0] != self.N or len(V3._CAP) != 1 or gp.pad_atoms is not None):
            return None
        sp = gp.inputs["pos"]
        if sp.shape != pos.shape or sp.dtype != pos.dtype:
            return None
        key = self._prep_key(gp)
        if self.prep is None or self.prep[0] != key:
            self._capture_prep(gp, cell, key)
        _, g, hf, hc, scell = self.prep
        with torch.no_grad():
            sp.copy_(pos)
            scell.copy_(cell)
            g.replay()
            torch.cuda.current_stream().synchronize()          # the one sync: flags of this call's list
        if hf[0] > (0.5 * self.skin) ** 2 and pbc is not None and not hf[2]:
            # skin exceeded: rebuild the candidates in place (same buffers -> same prep graph) and replay prep again.
            # The whole-call graph's other static inputs (atomic numbers, ...) are not refreshed on this path: if the
            # atoms were re-ordered (repartition) -> eager path
            if types is None or self.types0 is None or not torch.equal(types, self.types0):
                self.stats["fast_fallback"] += 1
                return None
            self._build(pos, cell, pbc)
            if self.prep is None:                          # candidate capacity outgrown -> eager path re-captures
                self.stats["fast_fallback"] += 1
                return None
            with torch.no_grad():
                g.replay()
                torch.cuda.current_stream().synchronize()
            self.stats["fast_rebuilds"] = self.stats.get("fast_rebuilds", 0) + 1
        if hf[0] > (0.5 * self.skin) ** 2 or hf[2] or hf[1] > self.E_cap or hc[2] or hc[3]:
            self.stats["fast_fallback"] += 1
            return None
        gp.graph.replay()
        self.stats["calls"] += 1
        self.stats["fast"] += 1
        return gp.out

    def _capture_prep(self, gp, cell, key):
        from dynamis_model.nnp.uma_fused import fused_block_v3 as V3
        cs = next(iter(V3._CAP.values()))
        topo = cs["topo"]
        sp, sei, soff = gp.inputs["pos"], gp.inputs["edge_index"], gp.inputs["cell_offsets"]
        scell = cell.detach().clone()
        hf = torch.zeros(3, dtype=torch.float64, pin_memory=True)
        hc = torch.zeros(4, dtype=torch.int32, pin_memory=True)

        def body():
            f, keep, off = self._measure_dev(sp, scell)
            self._compact(keep, off, self.N, sei, soff)
            topo.update(sei)
            hf.copy_(f, non_blocking=True)
            hc.copy_(topo.d["counts"], non_blocking=True)

        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                body()                                   # warm-up (allocator, lazy inits)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                body()
        self.prep = (key, g, hf, hc, scell)
        self.stats["prep_captures"] += 1
