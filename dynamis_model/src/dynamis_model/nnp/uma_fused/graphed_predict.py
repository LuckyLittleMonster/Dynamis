"""Whole-model CUDA graph for fairchem's MLIPPredictUnit.predict (energy + autograd forces) — NOTES_HOST.md.

One manual ``torch.cuda.graph`` capture of ``pred._run_inference`` (compiled model forward, the fused edge op in cap
mode recording its kernels directly, autograd backward for the forces, denorm / element-reference undo) plus the
single-system collation, with static input buffers. Per call: copy the input tensors into the static buffers,
replay, return the static outputs (overwritten by the next call: clone if you keep them).

Re-captured whenever the key (N, E, topology epoch, tensor keys / dtypes) changes; the first call after a change runs
the normal (ungraphed) path once as warm-up (its result is returned) and captures; later calls replay.
With pad= (edges -> E_cap, NOTES_HOST) and pad_atoms= (atoms -> N_cap ghost atoms, NOTES_NPAD) the key holds only the
capacities: neighbour-list and atom-count changes replay the same graph; re-capture only when E > E_cap or N > N_cap.
Requirements: single system (len(natoms) == 1), merge_mole fixed composition (checked by fairchem at capture only),
everything inside the model capturable (no host syncs) — true for uma-s + fused op in cap mode with an epoch set.
"""
import os
import time

import torch

from fairchem.core.units.mlip_unit.predict import _prepare_inference_gradients


_TOKEN = [0]


def fast_clone(data):
    """AtomicData.clone() without validate() (which syncs ~10 times: natoms.sum().item(), batch.max(), ...):
    same tensor clones, fresh key set; the batch statistics dicts are shared (read-only in predict)."""
    d = object.__new__(type(data))
    for k, v in data.__dict__.items():
        if torch.is_tensor(v):
            v = v.clone()
        elif k == "__keys__":
            v = set(v)
        object.__setattr__(d, k, v)
    return d


EDGE_KEYS = ("edge_index", "cell_offsets", "nedges")
PAD_CELLS = 8.0   # padding edges: self-loops shifted by (8, 8, 8) cells -> far beyond the cutoff (checked at capture)


GHOST_PER_NODE = 64   # max padding edges per ghost atom (the GPU packer keeps segment lengths in uint8)


def pad_edges(ei, off, N, E_cap, lo=None, max_per_ghost=GHOST_PER_NODE):
    """Pad an edge list grouped by target (one contiguous segment per target node, any segment order) to E_cap
    edges without host sync. N = node count of the (possibly atom-padded) system; nodes >= lo are ghost atoms
    (lo = None or N: no ghosts). The P = E_cap - E padding edges are self-loops t -> t with cell offset (8, 8, 8):
    up to max_per_ghost per ghost atom first (then real atoms keep exactly their own edge segments), the rest spread
    evenly over all nodes; each node's padding edges follow its own segment (edge-less nodes: new segments at the
    end), so the list stays grouped by target and every real edge keeps its relative order. A padding edge has
    distance >> cutoff, i.e. envelope 0 (torch.where) -> wigner_inv_envelope 0, Gaussian radial basis 0: it adds
    exact zeros to every message and its gradient w.r.t. the positions is exactly 0 (src == tgt, constant shift)."""
    E = ei.shape[1]
    P = E_cap - E
    assert P >= 0
    dev = ei.device
    tgt = ei[1]
    e = torch.arange(E, device=dev)
    nodes = torch.arange(N, device=dev)
    lo = N if lo is None else lo
    G = N - lo
    q = min(P, max_per_ghost * G) if G > 0 else 0     # host ints only
    R = P - q
    pad = (R // N) + (nodes < (R % N)).long()
    if q:
        k = nodes - lo
        pad = pad + torch.where(k >= 0, q // G + (k < (q % G)).long(), 0)
    deg = torch.zeros(N, dtype=torch.long, device=dev).index_add_(0, tgt, torch.ones_like(tgt))
    is_last = torch.ones(E, dtype=torch.bool, device=dev)
    is_last[:-1] = tgt[1:] != tgt[:-1]
    after = is_last.long() * pad[tgt]
    pr = e + (torch.cumsum(after, 0) - after)                 # new position of real edge e
    last = torch.full((N,), -1, dtype=torch.long, device=dev).scatter_reduce_(0, tgt, e, "amax")
    has = deg > 0
    pad0 = torch.where(has, 0, pad)                             # padding of edge-less nodes -> end of the list
    end0 = E + (pad * has.long()).sum() + (torch.cumsum(pad0, 0) - pad0)
    start = torch.where(has, pr[last.clamp(min=0)] + 1, end0)
    cum = torch.cumsum(pad, 0)
    j = torch.arange(P, device=dev)
    pn = torch.searchsorted(cum, j, right=True)                 # node of padding edge j
    pp = start[pn] + (j - (cum[pn] - pad[pn]))
    out_ei = torch.empty(2, E_cap, dtype=ei.dtype, device=dev)
    out_ei[:, pr] = ei
    out_ei[:, pp] = pn.to(ei.dtype).expand(2, P)
    out_off = torch.empty(E_cap, off.shape[1], dtype=off.dtype, device=dev)
    out_off[pr] = off
    out_off[pp] = PAD_CELLS
    return dict(edge_index=out_ei, cell_offsets=out_off,
                nedges=torch.full((1,), E_cap, dtype=torch.long, device=dev))


# ---------------------------------------------------------------------------------------------------------------
# Atom padding (NOTES_NPAD.md): N real atoms -> N_cap nodes; ghost atoms (Z = GHOST_Z, batch 0, pos 0) carry only their
# own padding self-loops (envelope 0) -> no edge to / from a real atom. Everything in uma-s that sums over the atoms of a
# system is masked so ghosts contribute exact zeros:
#   * energy head: per-atom energies * mask (MLP_EFS_Head.energy_block wrapper; runs in compute_energy, eager)
#   * balance_channels (charge channels 0:3 in uma-s-1p2): per-system channel sums over masked atoms, natoms = real N
#   * element references (undo_refs): ghost refs = 0 (elem_refs[0] is -1.4e-16, not 0 -> torch.where, not Z = 0)
# Per-node only (unaffected): atom / csd / dataset embedding, RMSNorm (mean over l, channels of one node), FFNs, the
# edge ops. MOLE: merged once on the real system (lazy init); fairchem's composition check runs on the real atoms.
GHOST_Z = 1
NODE_FILL = {"atomic_numbers": GHOST_Z}    # every other per-atom key: 0


class _MaskedEnergyBlock(torch.nn.Module):
    def __init__(self, inner, bb):
        super().__init__()
        self.inner = inner
        self._bb = [bb]          # not a submodule

    def forward(self, x):
        y = self.inner(x)
        m = self._bb[0]._npad_mask
        return y if m is None else y * m.view(-1, 1).to(y.dtype)


def _balance_masked_batched(emb, target, natoms, batch, mask, start_idx, end_idx, target_offset):
    """fairchem balance_channels_batched with the per-system sums taken over the real atoms only (mask)."""
    out_emb = emb.clone()
    ch = emb[:, 0, start_idx:end_idx]
    if len(natoms) == 1:   # deterministic column sum instead of fp32 atomics (index_add_ into one row; NOTES_DET.md)
        sums = (ch * mask.view(-1, 1).to(ch.dtype)).sum(0, keepdim=True)
    else:
        sums = torch.zeros(len(natoms), end_idx - start_idx, device=emb.device, dtype=emb.dtype)
        sums.index_add_(0, batch, ch * mask.view(-1, 1).to(ch.dtype))
    tgt = (target - target_offset).unsqueeze(1).expand(-1, end_idx - start_idx)
    corr = (sums - tgt) / natoms.unsqueeze(1)
    out_emb[:, 0, start_idx:end_idx] = ch - corr[batch]
    return out_emb


def _balance_channels_masked(self, x, charge, spin, natoms, batch):
    m = self._npad_mask
    if m is None:
        return type(self).balance_channels(self, x, charge, spin, natoms, batch)
    if self.charge_channel_end > self.charge_channel_start:
        x = _balance_masked_batched(x, charge, natoms, batch, m, self.charge_channel_start, self.charge_channel_end, 0.0)
    if self.spin_channel_end > self.spin_channel_start:
        x = _balance_masked_batched(x, spin, natoms, batch, m, self.spin_channel_start, self.spin_channel_end, 1.0)
    return x


def install_atom_mask(pred):
    """Idempotent: route the atom mask (backbone._npad_mask, None = no padding) into every per-system sum."""
    import types
    model = pred.model.module
    bb = model.backbone
    if getattr(bb, "_npad_installed", False):
        return bb
    from fairchem.core.common import gp_utils
    assert not gp_utils.initialized(), "atom padding: graph parallel not supported"
    bb._npad_mask, bb._npad_mask_b = None, None
    bb.balance_channels = types.MethodType(_balance_channels_masked, bb)
    nwrap = 0
    for mod in model.output_heads.modules():
        eb = getattr(mod, "energy_block", None)
        if isinstance(eb, torch.nn.Module) and not isinstance(eb, _MaskedEnergyBlock) and not isinstance(mod, _MaskedEnergyBlock):
            mod.energy_block = _MaskedEnergyBlock(eb, bb)
            nwrap += 1
    assert nwrap >= 1, "atom padding: no energy head found"
    for task in model.tasks.values():
        er = task.element_references
        if er is None or getattr(er, "_npad", False):
            continue
        orig = er.undo_refs

        def undo_refs(batch, tensor, _er=er, _orig=orig):
            mb = bb._npad_mask_b
            if mb is None and tensor.shape[0] != 1:
                return _orig(batch, tensor)
            refs_atom = _er.element_references[batch.atomic_numbers_full]
            if mb is not None:
                refs_atom = torch.where(mb, refs_atom, torch.zeros_like(refs_atom))
            if tensor.shape[0] == 1:   # single system: fixed-order sum, not scatter_reduce atomics (NOTES_DET.md)
                with torch.autocast(refs_atom.device.type, enabled=False):
                    return tensor + refs_atom.sum().view(1)
            with torch.autocast(refs_atom.device.type, enabled=False):
                refs = torch.zeros(tensor.shape, dtype=refs_atom.dtype, device=tensor.device).scatter_reduce(
                    0, batch.batch_full, refs_atom, reduce="sum")
            return tensor + refs
        er.undo_refs, er._npad = undo_refs, True
    bb._npad_installed = True
    return bb


def node_keys(data, N):
    return [k for k, v in data if torch.is_tensor(v) and k not in EDGE_KEYS and k != "natoms" and v.dim() >= 1
            and v.shape[0] == N]


def pad_atoms_data(data, N_cap):
    """copy of data (prepared, on device) with every per-atom tensor padded to N_cap rows by ghost atoms"""
    N = data.pos.shape[0]
    d = fast_clone(data)
    for k in node_keys(data, N):
        v = data[k]
        fill = torch.full((N_cap - N,) + tuple(v.shape[1:]), NODE_FILL.get(k, 0), dtype=v.dtype, device=v.device)
        object.__setattr__(d, k, torch.cat([v, fill], 0))
    return d


def _with_edges(data, edges):
    d = fast_clone(data)
    for k, v in edges.items():
        object.__setattr__(d, k, v)
    return d


# immediate tile-capacity check per new neighbour list in graph mode (one host sync, ~0.3-0.5 ms at 2k W=2); 0 -> the
# op's lazy check (an overflow then fails the NEXT call with OverflowError after one replay on a truncated tile list)
EAGER_CAP_CHECK = os.environ.get("DYNAMIS_UMA_GRAPH_EAGER_CAPCHECK", "1") == "1"


def _update_topology(edge_index, N):
    """Rebuild the fused op's GPU topology (all devices) from edge_index NOW, regardless of the epoch cache (the padded
    list is not what the caller's epoch refers to). Returns True if a capacity re-allocation happened."""
    from dynamis_model.nnp.uma_fused import fused_block_v3 as V3
    gens = {d: c["gen"] for d, c in V3._CAP.items()}
    for d, cs in list(V3._CAP.items()):
        cs["ep"], cs["ei"] = object(), None     # force the rebuild
        cs = V3._cap_topology(d, edge_index, N)
        # immediate capacity check (one host sync per new neighbour list; graph mode only): the op's lazy check would
        # raise OverflowError one call LATER, after a replay on an overflowed tile list (fatal in MD, NOTES_INTEG_M
        # R6). On overflow: re-allocate now (fresh tile-count measurement) -> the caller re-captures.
        if not EAGER_CAP_CHECK:
            continue
        try:
            V3._cap_check(cs)
        except OverflowError:
            cs["E_cap"] = -1                    # force _cap_topology's re-allocation branch
            cs["ep"], cs["ei"] = object(), None
            V3._cap_check(V3._cap_topology(d, edge_index, N))
    return {d: c["gen"] for d, c in V3._CAP.items()} != gens


def _epoch():
    from dynamis_model.nnp.uma_fused.fused_block import _TOPO_EPOCH
    return _TOPO_EPOCH[0]


class GraphedPredict:
    """pad: edge headroom (E_cap = pad * E; None = exact E, re-capture per nbr-list change). pad_atoms: atom headroom
    (N_cap = pad_atoms * N, ghost atoms, see install_atom_mask; None = exact N, re-capture per atom-count change).
    Re-capture only when E > E_cap or N > N_cap (capacities then grow with the same headroom)."""

    def __init__(self, pred, warmup_first=2, warmup_recapture=1, share_pool=True, fast_recapture=True,
                 pad=None, pad_atoms=None, agree=None):
        # agree: optional callable(bool) -> bool, called once per __call__ with this rank's "must re-capture" flag; it
        # must return the OR over all ranks (a collective). Multi-rank graphs that contain collectives / halo-exchange
        # barriers must re-capture on every rank at the same call; each rank then executes exactly one predict.
        self.agree = agree
        self.fast_recapture = fast_recapture
        self.cap_stream = None
        self.pad, self.E_cap, self._pad_ep = pad, None, object()
        assert pad_atoms is None or pad is not None, "pad_atoms needs edge padding (pad=...)"
        self.pad_atoms, self.N_cap, self._last_N, self._filled_N = pad_atoms, None, None, None
        self.bb = install_atom_mask(pred) if pad_atoms is not None else None
        self.mask_f = self.mask_b = None
        self.pred = pred
        self.key = None
        self.graph = None
        self.warmup_first, self.warmup_recapture = warmup_first, warmup_recapture
        self.pool = torch.cuda.graph_pool_handle() if share_pool else None
        self.ncapture = 0
        self.static = None
        self.nkeys = ()

    # same host prep as MLIPPredictUnit.predict (minus the single-atom shortcut); atom padding after the checks
    def _prep(self, data, N_nodes=None):
        p = self.pred
        dd = data.to(p.device).clone()
        dtype = p.inference_settings.base_precision_dtype
        for k, v in dd:
            if torch.is_tensor(v) and v.is_floating_point():
                dd[k] = v.to(dtype)
        p.model.module.on_predict_check(dd)          # MOLE composition check on the REAL atoms
        if N_nodes is not None:
            with torch.no_grad():
                dd = pad_atoms_data(dd, N_nodes)
        _prepare_inference_gradients(p.model.module.backbone, dd)
        return dd

    def _body(self, static):
        """the captured part: per-call clone (as predict does) + inference + single-system collation"""
        p = self.pred
        d = fast_clone(static)
        _prepare_inference_gradients(p.model.module.backbone, d)
        if self.bb is not None:
            self.bb._npad_mask, self.bb._npad_mask_b = self.mask_f, self.mask_b
        try:
            preds = p._run_inference(d, True)
        finally:
            if self.bb is not None:
                self.bb._npad_mask = self.bb._npad_mask_b = None
        out = {}
        dataset = static.dataset[0]
        for task in p.dataset_to_tasks[dataset]:
            v = preds[task.name]
            out[task.property] = v[0].unsqueeze(0) if task.level == "system" else v
        return out

    def _pad_nodes(self, data, N_nodes):
        """node range [0, n) that receives the padding self-loops (default: all nodes). Subclasses restrict it to
        nodes that already are edge targets (domain decomposition: the owned atoms): a padding loop on an edge-less
        node opens a new target segment, i.e. a tile slot (<= 7 nodes per tile) -> hundreds of extra tiles when the
        padding spills onto halo ghosts (tile-capacity overflow in MD, NOTES_INTEG_M R6)."""
        return N_nodes

    def _make_key(self, data, E_eff, N_eff):
        pad = self.pad is not None
        return (N_eff, E_eff, None if pad else _epoch(), tuple(data.dataset),
                tuple(sorted((k, v.dtype, () if (pad and k in EDGE_KEYS) else tuple(v.shape[1:]))
                             for k, v in data if torch.is_tensor(v))))

    def _real(self, out, N):
        """atom-level outputs of the real atoms (views of the static graph outputs)"""
        if self.pad_atoms is None:
            return out
        return {k: (v[:N] if (v.dim() >= 1 and v.shape[0] == self.N_cap) else v) for k, v in out.items()}

    def __call__(self, data):
        assert len(data.natoms) == 1, "GraphedPredict: single system only"
        N, E = data.pos.shape[0], data.edge_index.shape[1]
        ep = _epoch()
        edges = None      # padded edge tensors to load (None: unchanged since the last call)
        if self.pad_atoms is not None:
            if self.N_cap is None or N > self.N_cap:
                self.N_cap = int(N * self.pad_atoms) + 1
            Nn = self.N_cap
        else:
            Nn = N
        G = Nn - N        # ghost atoms
        pre = getattr(self, "prepadded", None)   # ovh (NOTES_OVH): caller passes an already padded list of E_cap edges
        if pre is not None:
            assert self.pad is not None and G == 0 and E == pre
            self.E_cap = pre
            key = self._make_key(data, self.E_cap, Nn)
            if ep is None or ep != self._pad_ep or key != self.key or self.graph is None or N != self._last_N:
                edges = {k: data[k] for k in EDGE_KEYS}
                self._pad_ep = ep
        elif self.pad is None:
            key = self._make_key(data, E, Nn)
        else:
            if self.E_cap is None or E + G > self.E_cap:     # every ghost gets >= 1 padding self-loop
                # with atom padding the edge capacity follows the atom capacity (E / N edges per atom at N_cap atoms):
                # N growing by the atom headroom must not overflow E_cap first
                self.E_cap = int(E * self.pad * Nn / N) + G + 1
            key = self._make_key(data, self.E_cap, Nn)
            if ep is None or ep != self._pad_ep or key != self.key or self.graph is None or N != self._last_N:
                edges = pad_edges(data.edge_index, data.cell_offsets, self._pad_nodes(data, Nn), self.E_cap,
                                  lo=N if G else None)
                self._pad_ep = ep
        self._last_N = N
        if key == self.key and self.graph is not None and edges is not None and ep is not None:
            # new neighbour list at a fixed padded shape: the graph (captured under a fixed epoch) holds no topology
            # update -> rebuild the fused op's GPU topology in place now (eager, no recapture), unless its capacity
            # is exceeded (re-allocation = new buffers -> re-capture)
            if _update_topology(edges["edge_index"], Nn):
                self.key = None
                self._realloc = True    # new op buffers / kernel shapes: the re-capture needs its warm-up
        need = key != self.key or self.graph is None
        self.need_local = need       # this rank's own verdict (before the cross-rank agreement), for diagnostics
        if self.agree is not None:
            need = bool(self.agree(need))
            if need and edges is None and self.pad is not None and pre is not None:
                edges = {k: data[k] for k in EDGE_KEYS}
            elif need and edges is None and self.pad is not None:    # forced by a peer: (re-)pad for the capture
                edges = pad_edges(data.edge_index, data.cell_offsets, self._pad_nodes(data, Nn), self.E_cap,
                                  lo=N if G else None)
                self._pad_ep = ep
        if need:
            self.key = None
            return self._real(self._recapture(data, data if edges is None else _with_edges(data, edges), key, Nn), N)
        with torch.no_grad():
            for k, buf in self.inputs.items():
                if self.pad is not None and k in EDGE_KEYS:
                    if edges is not None:
                        buf.copy_(edges[k])
                    continue
                if k in self.nkeys:          # atom padding: real rows; ghost rows refilled when N changed
                    buf[:N].copy_(data[k], non_blocking=True)
                    if G and N != self._filled_N:
                        buf[N:].fill_(NODE_FILL.get(k, 0))
                    continue
                buf.copy_(data[k], non_blocking=True)
            if self.pad_atoms is not None and N != self._filled_N:
                self.mask_f.zero_()[:N] = 1
                self.mask_b.zero_()[:N] = True
                self._filled_N = N
        self.graph.replay()
        return self._real(self.out, N)

    def _warmup(self, static, nw):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(nw):
                res = self._body(static)
        torch.cuda.current_stream().wait_stream(s)
        return {k: v.detach().clone() for k, v in res.items()}

    def _capture(self, static):
        from dynamis_model.nnp.uma_fused import fused_block_v3 as V3
        _TOKEN[0] += 1
        V3.CAPTURE_TOKEN[0] = _TOKEN[0]   # blocks 2.. reuse block 1's geometry pack inside this capture
        g = torch.cuda.CUDAGraph(keep_graph=True)
        # manual capture_begin/end instead of `with torch.cuda.graph(...)`: the context manager calls
        # torch.cuda.empty_cache(), which frees the (shared) pool's cached blocks -> the capture cudaMallocs GBs again
        # (re-capture 110 ms at 16k vs 46 at 2k)
        cur = torch.cuda.current_stream()
        if self.cap_stream is None:
            self.cap_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        self.cap_stream.wait_stream(cur)
        try:
            with torch.cuda.stream(self.cap_stream):
                g.capture_begin(pool=self.pool)
                try:
                    out = self._body(static)
                finally:
                    g.capture_end()
        finally:
            V3.CAPTURE_TOKEN[0] = None
        cur.wait_stream(self.cap_stream)
        t = time.perf_counter()
        g.instantiate()
        return g, {k: v.detach() for k, v in out.items()}, (time.perf_counter() - t) * 1e3

    def _recapture(self, data_real, data, key, N_nodes):
        from dynamis_model.nnp.uma_fused import fused_block_v3 as V3
        p = self.pred
        T = [time.perf_counter()]
        if not p.lazy_model_intialized:
            p.predict(data_real)
        # keep the old graph alive until the new capture has begun: destroying the last graph of a private pool
        # makes the pool's use_count 0 and capture_begin(pool=...) then fails an allocator assert (torch.cuda.graph
        # hides that with its empty_cache()). The old graph's freed blocks are reused by the new capture (same pool,
        # the old graph is never replayed again); its static outputs are dropped first.
        old_graph, self.graph, self.out = self.graph, None, None
        N = data.pos.shape[0]
        static = self._prep(data, N_nodes if self.pad_atoms is not None else None)
        self.inputs = {k: v for k, v in static if torch.is_tensor(v)}
        if self.pad_atoms is not None:
            self.nkeys = tuple(node_keys(data, N))
            dt = static.pos.dtype
            self.mask_f = torch.zeros(N_nodes, dtype=dt, device=static.pos.device)
            self.mask_f[:N] = 1
            self.mask_b = self.mask_f > 0
            self._filled_N = N
        if self.pad is not None:    # host checks (syncs) at capture only
            t = static.edge_index[1]
            nseg = int((t[1:] != t[:-1]).sum()) + 1
            assert nseg == int(t.unique().numel()), "GraphedPredict(pad=...): edges must be grouped by target"
            sh = torch.full((1, 3), PAD_CELLS, dtype=static.cell.dtype, device=static.cell.device) @ static.cell.squeeze(0)
            cut = p.model.module.backbone.cutoff
            assert static.edge_index.shape[1] == data.edge_index.shape[1] and float(sh.norm()) > 2 * cut, \
                "padding shift not beyond the cutoff"
        res, nw = None, 0
        realloc, self._realloc = getattr(self, "_realloc", False), False
        if self.ncapture > 0 and self.fast_recapture and not realloc:
            # no warm-up: update the fused op's GPU topology eagerly (outside the graph, same as the warm-up would);
            # a capacity re-allocation (new buffers / K2 compile) still needs the warm-up
            if not _update_topology(static.edge_index, static.pos.shape[0]):
                T.append(time.perf_counter())
                try:
                    g, out, t_inst = self._capture(static)
                except Exception as e:   # noqa: BLE001  (e.g. a dynamo recompile inside the capture)
                    print(f"GraphedPredict: capture without warm-up failed ({type(e).__name__}: {e}); warming up")
                    g = None
                if g is not None:
                    T.append(time.perf_counter())
                    g.replay()
                    res = {k: v.clone() for k, v in out.items()}
        if res is None:
            if self.pad is not None and V3._CAP:
                _update_topology(static.edge_index, static.pos.shape[0])
            nw = self.warmup_first if self.ncapture == 0 else self.warmup_recapture
            # warm-up outside capture: dynamo/inductor (re)compile, fused-op topology update + lazy capacity check
            res = self._warmup(static, nw)
            torch.cuda.synchronize()
            E_ = static.edge_index.shape[1]
            big = os.environ.get("DYNAMIS_UMA_BIG_CAPTURE", "auto")
            if big == "1" or (big == "auto" and E_ > V3._SHARED_POOL_MIN_EP):
                # NOTES_BIG: large systems -- free the warm-up's inner per-block graphs and the allocator cache before
                # the whole-call capture (else 3 copies of the per-layer transients; 64k atoms OOM on 184 GB)
                V3.release_inner_graphs(getattr(p.model.module.backbone, "_dynamis_fused", None) or [])
                torch.cuda.empty_cache()
            T = T[:1] + [time.perf_counter()]
            g, out, t_inst = self._capture(static)
            T.append(time.perf_counter())
        del old_graph
        torch.cuda.synchronize()
        T.append(time.perf_counter())
        self.timings = dict(nwarm=nw, warmup_ms=round((T[1] - T[0]) * 1e3, 2),
                            capture_ms=round((T[2] - T[1]) * 1e3 - t_inst, 2), instantiate_ms=round(t_inst, 2),
                            replay_ms=round((T[3] - T[2]) * 1e3, 2))
        self.graph, self.static, self.key, self.out = g, static, key, out
        self.ncapture += 1
        return res
