"""Fused UMA-s edge block, contract v3: NEW forward "B4" + NEW split backward.

    blk = FusedEdgeBlockV3(EdgeBlockWeights.from_edgewise(edgewise))
    out = blk.apply(x, edge_index, wigner, wigner_inv_env, radial)   # torch.autograd.Function
    out = blk.op(x, edge_index, wigner, wigner_inv_env, radial)      # torch.library custom op
                                                                     # (dynamis::uma_edge_block[_bwd], torch.compile)
Forward (B4, three kernels):
    K0  k0_rotate.k0 (Triton): A = radial * D x[src|tgt] in M-row order, FP16 [Ep, 2304]
    K1  k1_conv1.K1  (Triton): conv1 GEMMs + bias + sigmoid epilogue -> save_z (zp) / save_g (gate),
                               FP16 tile-blocked ilv (Ep/128, ncols/8, 128, 8)
    K2  cute_block_fwd_k2t (CuTe): z = act(zp) * g, conv2, inverse rotation + node reduction
                               (zp / g streamed by TMA with an L2 EVICT_FIRST hint)
Backward (split, fused_block_split._bwd_split): S0 cuBLAS Wt, S1 generated CUDA (dz/dh/dgate/dDinv),
S2 cuBLAS da, S3 generated CUDA (dx, dD, dradial). Saves zp / g only (no save_v, no saved y).
Radial packed ROW-MAJOR FP16 [Ep, 1536] (read by K0 and S3). Tiles: fused_block.pack_node_tiles
(window 32) == the tests' node_tiles_local (TILE_LOCAL=1) up to the even-tile padding the tests add
for 2-CTA clusters (K2t runs CLUSTER = 1; verified identical perm / slot / tile_nodes otherwise).

The old path (FusedEdgeBlock: single CuTe forward with save_v + bwd_dz / bwd_da / node_bwd) and
FusedEdgeBlockSplit (old forward + split backward) stay available for comparison.
Deterministic (no atomics). Weights frozen.
"""
import os
import weakref

import torch

from dynamis_model.nnp.uma_fused.fused_block import _KERNELS, _ilv_alloc
from dynamis_model.nnp.uma_fused.fused_block_split import FusedEdgeBlockSplit, _bwd_split
from dynamis_model.nnp.uma_fused.glue_kernels import gather_cast_f16, gather_half
from dynamis_model.nnp.uma_fused.k0_rotate import k0
from dynamis_model.nnp.uma_fused.k1_conv1 import K1
if os.environ.get("DYNAMIS_UMA_K1", "cute") == "cute":   # CuTe paired-CTA K1 (k1_cute.py, NOTES_K1C.md), same interface; "triton" = k1_conv1
    from dynamis_model.nnp.uma_fused.k1_cute import K1  # noqa: F811

K0_BE, K0_NW = 2, 2

# packed wigner / dinv, shared by all layers of one predict: (wigner, version, wigner_inv_env, version, topo) -> (d, dinv)
# (fairchem passes the very same wigner tensors to the 4 edge blocks; strong refs keep data_ptrs from being recycled)
_GEO_CACHE = {}
GEO_STATS = {"hit": 0, "miss": 0}
# NOTES_HOST: token of the current OUTER CUDA-graph capture (graphed_predict.GraphedPredict bumps it before each
# capture). Inside one outer capture the first block's geometry pack is recorded into the graph, so the later blocks
# of the same capture may reuse it (the hit holds at replay: same recorded order). None = unknown capturer (always
# re-pack, the old behaviour).
CAPTURE_TOKEN = [None]


# CUDA-graph mode (agent B, NOTES_B.md): per block one graph for K0/K1/K2 and one for S0-S3, captured per
# (topology, N, E); eager work per call = the packing gathers into static buffers + two graph replays.
CUDA_GRAPH_DEFAULT = os.environ.get("DYNAMIS_UMA_CUDA_GRAPH", "0") == "1"


class FusedEdgeBlockV3(FusedEdgeBlockSplit):
    def __init__(self, w, device="cuda", cuda_graph=None):
        super().__init__(w, device)
        self.cuda_graph = CUDA_GRAPH_DEFAULT if cuda_graph is None else cuda_graph
        self._gs = None       # CUDA-graph state (static buffers + graphs), see _fwd_graphed
        dev = self.device
        self.k1 = K1(w.W0.to(dev), w.W1.to(dev), w.W2.to(dev), w.b0.to(dev))
        # K2 never reads save_v (contract v2/v3) but its host signature takes one: 1-row dummy
        self._dummy_v = torch.zeros(1, 9 * w.C, device=dev, dtype=torch.float16)

    def prepare_graph(self, edge_index, wigner, wigner_inv_env, radial):
        """as FusedEdgeBlock.prepare_graph, but (a) radial fp32 -> packed FP16 in one Triton pass and
        (b) packed wigner / dinv cached across the layers of one predict (same tensors, same version)."""
        topo = self.prepare_topology(edge_index)
        E = edge_index.shape[1]
        g = dict(topo)
        hit = _GEO_CACHE.get(self.device)
        if (hit is not None and hit[0] is wigner and hit[1] == wigner._version and hit[2] is wigner_inv_env
                and hit[3] == wigner_inv_env._version and hit[4] is topo):
            d, dinv = hit[5]
            GEO_STATS["hit"] += 1
        else:
            pc = topo["pc"]
            d = wigner.reshape(E, 81).float().index_select(0, pc)
            dinv = self._pack(topo, wigner_inv_env.reshape(E, 81).float())
            _GEO_CACHE[self.device] = (wigner, wigner._version, wigner_inv_env, wigner_inv_env._version, topo,
                                       (d, dinv))
            GEO_STATS["miss"] += 1
        r = radial.reshape(E, -1)
        if r.stride(1) != 1:
            r = r.half().index_select(0, topo["pc"])
        else:
            r = gather_cast_f16(r, topo["pc"])
        g.update(d=d, r=r, dinv=dinv)
        return g

    # custom-op hooks (fused_block.uma_edge_block / _bwd dispatch on these)
    @staticmethod
    def fwd_impl(blk, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
        if blk.cuda_graph == "cap" and graph is None:
            return _fwd_cap(blk, x, edge_index, wigner, wigner_inv_env, radial)
        if blk.cuda_graph and graph is None:
            return _fwd_graphed(blk, x, edge_index, wigner, wigner_inv_env, radial)
        return _fwd_b4(blk, x, edge_index, wigner, wigner_inv_env, radial, graph)

    @staticmethod
    def bwd_impl(blk, state, dOut):
        if state.get("graphed") == "cap":
            dx, dD, ddinv, drad = _bwd_cap(blk, state, dOut)
        elif state.get("graphed"):
            dx, dD, ddinv, drad = _bwd_graphed(blk, state, dOut)
        else:
            dx, dD, ddinv, drad = _bwd_split(blk, state, dOut)
        return dx, dD, ddinv, drad.to(state.get("rdtype", drad.dtype))   # FP16 radial input -> FP16 grad

    def apply(self, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
        return _V3Fn.apply(x, wigner, wigner_inv_env, radial, self, edge_index, graph)

    def __call__(self, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
        """forward only (still writes zp / g: K2 reads them)"""
        return _fwd_b4(self, x, edge_index, wigner, wigner_inv_env, radial, graph)[0]


def _fwd_b4(blk, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
    k2_host = _k2_host()
    g = graph if graph is not None else blk.prepare_graph(edge_index, wigner, wigner_inv_env, radial)
    dev, H, C = blk.device, blk.H, blk.C
    Ep = g["slot"].numel()
    r = g["r"]
    assert r.dim() == 2 and r.dtype == torch.float16, "contract v3: packed radial row-major FP16"
    x16 = x.detach().half().contiguous()
    A = torch.empty(Ep, 2304, device=dev, dtype=torch.float16)
    k0[(Ep // K0_BE,)](x16, g["src"], g["tgt"], g["d"], r, A, BE=K0_BE, SCALE=1, num_warps=K0_NW)
    sz = _ilv_alloc(Ep, 9 * H, torch.float16, dev)
    sg = _ilv_alloc(Ep, 2 * H, torch.float16, dev)
    blk.k1(A, sz, sg)
    del A
    out = torch.zeros(x.shape[0], 9, C, device=dev)
    wt = blk.weights
    args = [wt[k] for k in ("wg", "w1", "w2", "ws", "v1", "v2", "v0", "b0", "c0")]
    args += [x16, g["src"], g["tgt"], g["d"], r, g["dinv"], g["slot"], g["tile_nodes"], out, blk._dbg,
             _tile_count(g), sz, sg, blk._dummy_v]
    _k2(blk, k2_host, args)
    state = dict(g=g, save=(sz, sg, None), x=x.detach(),
                 shapes=(wigner.shape, wigner_inv_env.shape, radial.shape, edge_index.shape[1]),
                 rdtype=radial.dtype)
    return out, state


GATHER_HALF = os.environ.get("DYNAMIS_UMA_GATHER_HALF", "1") == "1"   # fused radial cast + gather (graph modes)
DEVICE_COUNTS = os.environ.get("DYNAMIS_UMA_DEVICE_COUNTS", "1") == "1"   # cap mode: skip padding tiles


def _tile_count(g):
    """[1] int32 device tensor = number of tiles (static topology: all of them)"""
    if "_tcount" not in g:
        g["_tcount"] = torch.full((1,), g["slot"].numel() // 128, dtype=torch.int32, device=g["slot"].device)
    return g["_tcount"]


K2_MODULE = os.environ.get("DYNAMIS_UMA_K2", "cute_block_fwd_k2c")   # k2w (agent k2: 2 epilogue WGs + 4-stage V ring) | k2t


def _k2_host():
    import importlib
    return importlib.import_module("dynamis_model.nnp.uma_fused." + K2_MODULE).block_fwd_host


def _k2(blk, host, tensors):
    """K2t launch on torch's current stream (needed for CUDA-graph capture)"""
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack
    import cutlass.cute as cute
    cu = [from_dlpack(t, assumed_align=16) for t in tensors] + [blk.num_ctas]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = ("fwd_k2_s", K2_MODULE) + tuple(tuple(t.shape) for t in tensors)
    if key not in _KERNELS:
        _KERNELS[key] = cute.compile(host, *cu, stream, 0, False)
    _KERNELS[key](*cu, stream)


# gather_half (fused radial cast + gather): glue_kernels.gather_half


# ------------------------------------------------------------------ CUDA-graph mode
def _graph_state(blk, topo, x, E):
    key = (id(topo), tuple(x.shape), E)
    gs = blk._gs
    if gs is not None and gs["key"] == key and gs["topo"] is topo:
        return gs
    blk._gs = None
    dev, H = blk.device, blk.H
    Ep = topo["slot"].numel()
    gs = dict(key=key, topo=topo, E=E,
              x32=torch.empty(x.shape, device=dev, dtype=torch.float32),
              d=torch.empty(Ep, 81, device=dev, dtype=torch.float32),
              dinv=torch.empty(Ep, 81, device=dev, dtype=torch.float32),
              r=torch.empty(Ep, 1536, device=dev, dtype=torch.float16),
              dout=torch.empty(x.shape[0], 9, blk.C, device=dev, dtype=torch.float32))
    gs["pool"], gs["shared_pool"] = _pool_for(dev, Ep)
    gs["g"] = dict(topo, d=gs["d"], dinv=gs["dinv"], r=gs["r"])
    blk._gs = gs
    return gs


def _fwd_graph_body(blk, gs, mask_dinv=True):
    g = gs["g"]
    if mask_dinv:     # cap mode: dinv is masked once per predict when packed (shared geometry, _cap_geo)
        g["dinv"].masked_fill_(g["padz"].view(-1, 1), 0.0)
    x16 = gs["x32"].half()
    Ep = g["slot"].numel()
    A = torch.empty(Ep, 2304, device=blk.device, dtype=torch.float16)
    cnt = g.get("counts")
    if getattr(blk, "k0_fill", None) is not None:   # radial fold, CuTe K0r (fused_block_rad, RAD_FWD=k0rc)
        blk.k0_fill(g, x16, A, cnt if DEVICE_COUNTS else None)
    elif cnt is not None and DEVICE_COUNTS:
        k0[(Ep // K0_BE,)](x16, g["src"], g["tgt"], g["d"], g["r"], A, BE=K0_BE, SCALE=1, cnt_ptr=cnt, DYN=True,
                           num_warps=K0_NW)
    else:
        k0[(Ep // K0_BE,)](x16, g["src"], g["tgt"], g["d"], g["r"], A, BE=K0_BE, SCALE=1, num_warps=K0_NW)
    sz = _ilv_alloc(Ep, 9 * blk.H, torch.float16, blk.device)
    sg = _ilv_alloc(Ep, 2 * blk.H, torch.float16, blk.device)
    blk.k1(A, sz, sg, cnt if DEVICE_COUNTS else None)
    del A
    out = torch.zeros(gs["x32"].shape[0], 9, blk.C, device=blk.device)
    k2_host = _k2_host()
    wt = blk.weights
    args = [wt[k] for k in ("wg", "w1", "w2", "ws", "v1", "v2", "v0", "b0", "c0")]
    args += [x16, g["src"], g["tgt"], g["d"], g["r"], g["dinv"], g["slot"], g["tile_nodes"], out, blk._dbg,
             cnt if (cnt is not None and DEVICE_COUNTS) else _tile_count(g), sz, sg, blk._dummy_v]
    _k2(blk, k2_host, args)
    return out, sz, sg


# NOTES_BIG: one CUDA-graph memory pool shared by every block's forward and backward graph (per device). The graphs are
# captured in the order they are replayed every predict (fwd 0..L-1, bwd L-1..0) on one stream, outputs a later graph
# reads (fwd_out / bwd_out) stay referenced -> never reused; only transients (A [Ep,2304], dA, dh, ...) share memory.
# Per-block pools cost ~L x (A + dA + dh ...): at 64k atoms (Ep 2.36M) ~150 GB of pools -> OOM on a 184 GB GPU.
# DYNAMIS_UMA_SHARED_POOL: "auto" (default; shared when Ep > 1M packed edges), "1" always, "0" never.
_SHARED_POOLS = {}
_SHARED_POOL_MIN_EP = int(os.environ.get("DYNAMIS_UMA_SHARED_POOL_MIN_EP", "1000000"))


def _pool_for(dev, Ep):
    mode = os.environ.get("DYNAMIS_UMA_SHARED_POOL", "auto")
    if mode == "1" or (mode == "auto" and Ep > _SHARED_POOL_MIN_EP):
        key = torch.device(dev).index if torch.device(dev).index is not None else torch.cuda.current_device()
        if key not in _SHARED_POOLS:
            _SHARED_POOLS[key] = torch.cuda.graph_pool_handle()
        return _SHARED_POOLS[key], True
    return torch.cuda.graph_pool_handle(), False


def release_inner_graphs(blocks):
    """NOTES_BIG: drop the per-block cap-mode CUDA graphs (+ their pool) captured by an eager warm-up. Used by
    GraphedPredict for large systems right before the whole-call capture, which records the kernels directly and never
    replays these graphs: otherwise the warm-up's inner pool, the allocator cache and the outer pool all hold a copy of
    the per-layer transients (64k atoms: OOM). The graphs are re-captured lazily if an eager call needs them again."""
    n = 0
    for blk in blocks:
        gs = getattr(blk, "_gs", None)
        if gs is None:
            continue
        for k in ("fwd", "fwd_out", "bwd", "bwd_out"):
            if gs.pop(k, None) is not None:
                n += 1
        if gs.get("shared_pool"):   # a pool whose last graph died cannot be captured into again: fresh handle
            gs["pool"] = None
    _SHARED_POOLS.clear()
    for blk in blocks:
        gs = getattr(blk, "_gs", None)
        if gs is not None and gs.get("pool", 0) is None:
            gs["pool"], gs["shared_pool"] = _pool_for(blk.device, gs["topo"]["slot"].numel())
    return n


def _capture(gs, fn):
    """warm up (compiles / autotunes outside the capture) then capture fn into a CUDA graph"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    if gs.get("shared_pool"):     # NOTES_BIG: hand the warm-up transients back before the pool grows (large systems)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, pool=gs["pool"]):
        res = fn()
    return cg, res


def _fwd_graphed(blk, x, edge_index, wigner, wigner_inv_env, radial):
    topo = blk.prepare_topology(edge_index)
    E = edge_index.shape[1]
    gs = _graph_state(blk, topo, x, E)
    pc = topo["pc"]
    # eager per call: packing gathers straight into the static buffers (same ops as prepare_graph)
    gs["x32"].copy_(x)
    torch.index_select(wigner.reshape(E, 81), 0, pc, out=gs["d"])
    torch.index_select(wigner_inv_env.reshape(E, 81), 0, pc, out=gs["dinv"])
    if radial.dtype == torch.float32 and GATHER_HALF:
        gather_half(radial.reshape(E, -1).contiguous(), pc, gs["r"])
    else:
        torch.index_select(radial.half(), 0, pc, out=gs["r"])
    if "fwd" not in gs:
        gs["fwd"], gs["fwd_out"] = _capture(gs, lambda: _fwd_graph_body(blk, gs))
    gs["fwd"].replay()
    out, sz, sg = gs["fwd_out"]
    state = dict(graphed=True, gs=gs, g=gs["g"], save=(sz, sg, None), x=gs["x32"],
                 shapes=(wigner.shape, wigner_inv_env.shape, radial.shape, E))
    # NOTE: out lives in the graph pool and is overwritten by this block's next forward replay
    return out, state


def _bwd_graphed(blk, state, dOut):
    gs = state["gs"]
    gs["dout"].copy_(dOut)
    if "bwd" not in gs:
        st = dict(state, x=gs["x32"])
        gs["bwd"], gs["bwd_out"] = _capture(gs, lambda: _bwd_split(blk, st, gs["dout"]))
    gs["bwd"].replay()
    return gs["bwd_out"]


# ------------------------------------------------------------------ capacity mode (cuda_graph="cap")
# Topology packed on the GPU (gpu_pack.GPUTopology) into buffers of fixed capacity (tiles, nodes, edges), rebuilt
# in place without host sync whenever the neighbour list changes; padding tiles have Dinv = 0. All kernel shapes
# and buffer addresses depend on the capacity only -> one cute.compile and one graph capture per capacity.
CAP_HEADROOM = float(os.environ.get("DYNAMIS_UMA_CAP_HEADROOM", "1.15"))
CAP_MEASURED = os.environ.get("DYNAMIS_UMA_CAP_MEASURED", "1") == "1"
# node-capacity headroom (round 5, NOTES_ROUND5.md): in multi-GPU MD the padded ghost capacity regrows (N_full jumps
# ~+10 %); N > N_cap re-allocates the op (new buffer shapes -> ~15 s CuTe re-compile in the middle of a run).
# Default = CAP_HEADROOM (unchanged behaviour); e.g. 1.5 keeps N_cap ahead of the ghost regrowths.
CAP_N_HEADROOM = float(os.environ.get("DYNAMIS_UMA_CAP_N_HEADROOM", str(CAP_HEADROOM)))
CAP_FILL = 0.85            # tile capacity = E_cap / (128 * CAP_FILL) (measured fill 94-97 % with window 32)
_CAP = {}                  # device -> shared capacity state (topology + static per-edge buffers' sizes)


def _cap_topology(dev, edge_index, N):
    from dynamis_model.nnp.uma_fused.fused_block import _TOPO_EPOCH
    from dynamis_model.nnp.uma_fused.gpu_pack import GPUTopology
    E = edge_index.shape[1]
    cs = _CAP.get(dev)
    if cs is None or E > cs["E_cap"] or N > cs["N_cap"]:
        from dynamis_model.nnp.uma_fused.gpu_pack import pack_node_tiles_gpu
        E_cap = int(E * CAP_HEADROOM) + 1
        N_cap = int(N * CAP_N_HEADROOM) + 1
        # (re)allocation only: pack once at a safe capacity (<= one tile per segment) and read the tile count
        # (the only host sync of the capacity path); tile capacity = measured tiles * headroom
        T = int(pack_node_tiles_gpu(edge_index[1], N + 1, seg_cap=N)[3][0])
        tile_cap = int(T * CAP_HEADROOM) + 1 if CAP_MEASURED else -(-E_cap // int(128 * CAP_FILL))
        cs = dict(E_cap=E_cap, N_cap=N_cap, gen=(cs["gen"] + 1 if cs else 0),
                  topo=GPUTopology(tile_cap, N_cap, dev), ei=None, ver=None, ep=None, pending=None, upd=0,
                  geo=None)
        _CAP[dev] = cs
    ep = _TOPO_EPOCH[0]
    same = (cs["ei"] is edge_index and cs["ver"] == edge_index._version) or (ep is not None and cs["ep"] == ep)
    capturing = torch.cuda.is_current_stream_capturing()
    if not same or cs["topo"].d is None:
        if capturing:   # inside an outer CUDA graph (torch.compile reduce-overhead): no lazy check / pinned copy
            cs["topo"].update(edge_index)
            cs["ei"], cs["ver"], cs["ep"] = edge_index, edge_index._version, ep
            cs["upd"] += 1
            return cs
        _cap_check(cs)
        cs["topo"].update(edge_index)
        cs["ei"], cs["ver"], cs["ep"] = edge_index, edge_index._version, ep
        cs["upd"] += 1
        # lazy capacity check: counts copied to pinned memory now, verified at the next rebuild (no sync here)
        h = torch.empty(4, dtype=torch.int32, pin_memory=True)
        h.copy_(cs["topo"].d["counts"], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        cs["pending"] = (h, ev)
    return cs


def _cap_check(cs):
    if cs.get("pending") is None:
        return
    h, ev = cs["pending"]
    ev.synchronize()
    cs["pending"] = None
    if h[3]:
        raise ValueError("a target degree exceeds the tile size 128" if h[3] == 1 else
                         "edges not grouped by target / more target segments than the node capacity")
    if h[2]:
        raise OverflowError(f"tile capacity {cs['topo'].tile_cap} exceeded ({int(h[0])} tiles): results of the "
                            "previous neighbour list are invalid; raise DYNAMIS_UMA_CAP_HEADROOM")


def _cap_geo(cs, wigner, wigner_inv_env):
    """Packed wigner `d` / masked `dinv` at capacity, shared by all blocks on the device (merge of agent A's per-predict
    geometry cache with the cap mode): packed by the first block of a predict, reused by the others (their captured
    graphs read the same fixed-address buffers). Valid while the wigner / wigner_inv_env tensors are the same objects
    (weakrefs: a freed tensor whose address is recycled cannot alias) with unchanged _version (in-place edits) and the
    topology has not been rebuilt (cs["upd"], bumped by every GPUTopology.update; a capacity re-allocation creates a
    new cs and thus new buffers). The backward of every block reads the buffers too: valid because a predict's
    backward runs before the next predict's first forward (same rule as the blocks' graph-pool outputs).
    Inside an outer CUDA-graph capture the buffers are always re-packed (a hit decided at capture time would not hold
    at replay) and the cache is cleared."""
    geo = cs["geo"]
    if geo is None:
        Ep = cs["topo"].d["slot"].numel()
        dev = wigner.device
        geo = cs["geo"] = dict(d=torch.empty(Ep, 81, device=dev, dtype=torch.float32),
                               dinv=torch.empty(Ep, 81, device=dev, dtype=torch.float32), key=None)
    key = (cs["upd"], wigner._version, wigner_inv_env._version)
    capturing = torch.cuda.is_current_stream_capturing()
    tok = CAPTURE_TOKEN[0] if capturing else None
    if (geo["key"] == key and geo.get("tok") == tok and (not capturing or tok is not None)
            and geo["w"]() is wigner and geo["wi"]() is wigner_inv_env):
        GEO_STATS["hit"] += 1
        return geo
    topo = cs["topo"].d
    E = wigner.shape[0]
    torch.index_select(wigner.reshape(E, 81), 0, topo["pc"], out=geo["d"])
    torch.index_select(wigner_inv_env.reshape(E, 81), 0, topo["pc"], out=geo["dinv"])
    geo["dinv"].masked_fill_(topo["padz"].view(-1, 1), 0.0)
    if capturing and tok is None:
        geo["key"] = None
    else:
        geo.update(key=key, tok=tok, w=weakref.ref(wigner), wi=weakref.ref(wigner_inv_env))
        GEO_STATS["miss"] += 1
    return geo


def _fwd_cap(blk, x, edge_index, wigner, wigner_inv_env, radial):
    dev = blk.device
    N, E = x.shape[0], edge_index.shape[1]
    cs = _cap_topology(dev, edge_index, N)
    topo = cs["topo"].d
    geo = _cap_geo(cs, wigner, wigner_inv_env)
    gs = blk._gs
    if gs is None or gs["key"] != ("cap", cs["gen"]):
        Ep = topo["slot"].numel()
        gs = dict(key=("cap", cs["gen"]), topo=topo, E=None,
                  x32=torch.zeros(cs["N_cap"], *x.shape[1:], device=dev, dtype=torch.float32),
                  d=geo["d"], dinv=geo["dinv"],      # shared by all blocks (fixed addresses per capacity)
                  r=torch.empty(Ep, 1536, device=dev, dtype=torch.float16),
                  dout=torch.zeros(cs["N_cap"], 9, blk.C, device=dev, dtype=torch.float32))
        gs["pool"], gs["shared_pool"] = _pool_for(dev, Ep)
        gs["g"] = dict(topo, d=gs["d"], dinv=gs["dinv"], r=gs["r"])
        blk._gs = gs
    pc = topo["pc"]
    gs["x32"][:N].copy_(x)
    if getattr(blk, "radial_fill", None) is not None:   # radial fold (fused_block_rad): radial = h W^T + b -> gs["r"]
        blk.radial_fill(radial, pc, gs["r"], topo["counts"] if DEVICE_COUNTS else None)
    elif radial.dtype == torch.float32 and GATHER_HALF:
        gather_half(radial.reshape(E, -1).contiguous(), pc, gs["r"], topo["counts"] if DEVICE_COUNTS else None)
    else:
        torch.index_select(radial.half(), 0, pc, out=gs["r"])
    if torch.cuda.is_current_stream_capturing():
        out, sz, sg = _fwd_graph_body(blk, gs, False)     # outer capture (cudagraph trees): record the kernels directly
    else:
        if "fwd" not in gs:
            gs["fwd"], gs["fwd_out"] = _capture(gs, lambda: _fwd_graph_body(blk, gs, False))
        gs["fwd"].replay()
        out, sz, sg = gs["fwd_out"]
    state = dict(graphed="cap", gs=gs, g=gs["g"], save=(sz, sg, None), x=gs["x32"], N=N, E=E,
                 shapes=(wigner.shape, wigner_inv_env.shape, radial.shape, E))
    return out[:N], state


def _bwd_cap(blk, state, dOut):
    gs, N, E = state["gs"], state["N"], state["E"]
    gs["dout"][:N].copy_(dOut)
    Ec = gs["d"].shape[0]     # per-edge outputs at capacity rows (>= E_cap); views [:E] returned
    st = dict(state, x=gs["x32"], shapes=(None, None, None, Ec))
    if torch.cuda.is_current_stream_capturing():
        dx, dD, ddinv, drad = _bwd_split_raw(blk, st, gs["dout"])
    else:
        if "bwd" not in gs:
            gs["bwd"], gs["bwd_out"] = _capture(gs, lambda: _bwd_split_raw(blk, st, gs["dout"]))
        gs["bwd"].replay()
        dx, dD, ddinv, drad = gs["bwd_out"]
    ws, wis, rs, _ = state["shapes"]
    return dx[:N], dD[:E].view(ws), ddinv[:E].view(wis), drad[:E].view(rs)


def _bwd_split_raw(blk, state, dOut):
    """_bwd_split without the final reshapes (per-edge outputs [num_out, ...] at capacity)"""
    from dynamis_model.nnp.uma_fused.split_s1_cu import s1_cu
    from dynamis_model.nnp.uma_fused.node_geo_cu import node_geo_cu
    g, (sz, sg, _sv), x = state["g"], state["save"], state["x"]
    dev = blk.device
    Ep = g["slot"].numel()
    num_out = state["shapes"][3]
    orig = g["orig"]
    dh, ddinv = s1_cu(blk.s1w, sz, sg, g["dinv"], g["tgt"], dOut, orig, num_out,
                      g.get("counts") if DEVICE_COUNTS else None)
    da = [torch.empty(Ep, n, device=dev, dtype=torch.float16) for n in (768, 1024, 512)]
    flag = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    try:
        torch.mm(dh[:, :640], blk.W16[0], out=da[0])
        torch.mm(dh[:, 640:1152], blk.W16[1], out=da[1])
        torch.mm(dh[:, 1152:], blk.W16[2], out=da[2])
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flag
    if getattr(blk, "s3_rad", None) is not None:     # radial fold: S3 variant + dh GEMM -> "drad" = dh [num_out, 128]
        dx, dD, drad = blk.s3_rad(x, g, da, orig, num_out)
    else:
        dx, dD, drad = node_geo_cu(x, g["d"], da, g["r"], g["csr"], orig, num_out, 0)
    return dx, dD, ddinv, drad


class _V3Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wigner, wigner_inv_env, radial, blk, edge_index, graph):
        out, ctx.state = _fwd_b4(blk, x, edge_index, wigner, wigner_inv_env, radial, graph)
        ctx.blk = blk
        return out

    @staticmethod
    def backward(ctx, dOut):
        state, ctx.state = ctx.state, None
        return FusedEdgeBlockV3.bwd_impl(ctx.blk, state, dOut) + (None, None, None)
