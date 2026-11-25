"""Host-side wrapper for the fused UMA-s edge-block forward (cute_block_fwd.py).

Same inputs as fairchem's umas_fast_gpu ``Edgewise`` block (node features after
norm_1, edge_index grouped by target, Wigner D, envelope * D^-1, per-layer
radial weights) -> node messages [N, 9, C].

    blk = FusedEdgeBlockFwd(EdgeBlockWeights.from_edgewise(edgewise))      # forward only
    out = blk(x, edge_index, wigner, wigner_inv_env, radial)

    blk = FusedEdgeBlock(EdgeBlockWeights.from_edgewise(edgewise))         # forward + backward
    out = blk.apply(x, edge_index, wigner, wigner_inv_env, radial)        # torch.autograd

Status: B200 (sm_100a), UMA-s shapes (lmax = mmax = 2, C = H = 128), weights frozen.
Tile packing runs on the host (~0.4 s for 580k edges) and is cached per edge_index tensor
(prepare_topology); per call only wigner / wigner_inv_env / radial are re-packed on the GPU.
Kernels are compiled per input-shape key (first call ~50 s). See DESIGN.md.
"""

import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from dynamis_model.nnp.uma_fused.reference import EdgeBlockWeights
from dynamis_model.nnp.uma_fused.cute_block_fwd import MAX_SLOTS, W_KB, block_fwd_host


def m1_col_perm():
    """W1 column order matching the producers' K order (rows (M3,M5) / (M4,M6) per 32-ch chunk)."""
    perm = []
    for kt in range(16):
        half, cch, pair = kt // 8, (kt % 8) // 2, kt % 2
        for row in ((0, 2) if pair == 0 else (1, 3)):
            perm += [row * 256 + half * 128 + cch * 32 + i for i in range(32)]
    return perm


def m2_col_perm():
    perm = []
    for kt in range(8):
        half, cch = kt // 4, kt % 4
        for row in (0, 1):
            perm += [row * 256 + half * 128 + cch * 32 + i for i in range(32)]
    return perm


def pack_node_tiles(tgt, max_edges=128, max_slots=MAX_SLOTS, window=32):
    """Pack whole target segments (edges must be grouped by target) into tiles of
    <= max_edges edges and <= max_slots targets, padded to max_edges.

    Locality-preserving: segments are walked in graph (cell) order; a tile starts with
    the next unassigned segment and is filled with the largest segments that still fit
    from a look-ahead window (window=32 measured best: 94% fill, best L2 locality of the
    source gathers). Returns perm [T*max_edges] (edge index or -1 for padding),
    slot [T*max_edges] (target slot inside the tile), tile_nodes [T, max_slots]."""
    t = tgt.cpu()
    E = t.numel()
    brk = torch.nonzero(t[1:] != t[:-1]).flatten() + 1
    starts = torch.cat([torch.tensor([0]), brk]).tolist()
    ends = starts[1:] + [E]
    n = len(starts)
    if n and max(e - s for s, e in zip(starts, ends)) > max_edges:
        raise ValueError(f"a target degree exceeds the tile size {max_edges}")
    used = [False] * n
    tiles = []
    head = 0
    while head < n:
        while head < n and used[head]:
            head += 1
        if head >= n:
            break
        used[head] = True
        cur = [(starts[head], ends[head])]
        room = max_edges - (ends[head] - starts[head])
        while len(cur) < max_slots:
            best, bl = -1, 0
            for k in range(head + 1, min(n, head + 1 + window)):
                ln = ends[k] - starts[k]
                if not used[k] and bl < ln <= room:
                    best, bl = k, ln
            if best < 0:
                break
            used[best] = True
            cur.append((starts[best], ends[best]))
            room -= bl
        tiles.append(cur)
    nt = len(tiles)
    perm = torch.full((nt * max_edges,), -1, dtype=torch.long)
    slot = torch.zeros(nt * max_edges, dtype=torch.int32)
    tnodes = torch.full((nt, max_slots), -1, dtype=torch.int32)
    for ti, sg in enumerate(tiles):
        p = ti * max_edges
        for si, (s, e) in enumerate(sg):
            perm[p:p + e - s] = torch.arange(s, e)
            slot[p:p + e - s] = si
            tnodes[ti, si] = int(t[s])
            p += e - s
    return perm, slot, tnodes


_TOPO_CACHE = {}  # device -> (edge_index copy, packed topology)
_TOPO_EPOCH = [None]


def set_topology_epoch(epoch):
    """Declare the neighbour-list generation (e.g. a counter the MD driver bumps at every rebuild).
    While an epoch is set, the topology cache is hit by epoch alone: no torch.equal content check,
    i.e. no device->host sync per model call. None (default) = content check as before."""
    _TOPO_EPOCH[0] = epoch
_KERNELS = {}     # compiled CuTe kernels, keyed by (name, argument shapes, constexprs)


class FusedEdgeBlockFwd:
    """Fused forward of one UMA-s Edgewise block (FP16 operands, fp32 accumulation)."""

    def __init__(self, w: EdgeBlockWeights, device="cuda"):
        self.device = torch.device(device)
        dev = self.device

        def pack2(m):
            """256-row weights: two K slabs of W_KB per 512 x W_KB stage (no padding rows)"""
            K, wk = m.shape[1], W_KB
            v = m.to(dev).half().view(256, K // (2 * wk), 2, wk)
            return torch.cat((v[:, :, 0].reshape(256, K // 2), v[:, :, 1].reshape(256, K // 2)), 0).contiguous()

        def pad_rows(m, rows=512):
            o = torch.zeros(rows, m.shape[1], device=dev, dtype=torch.float16)
            o[: m.shape[0]] = m.to(dev).half()
            return o

        self.weights = dict(
            wg=pack2(w.W0[:256]),
            w1=w.W1.to(dev).half()[:, m1_col_perm()].contiguous(),
            w2=pack2(w.W2[:, m2_col_perm()]),
            ws=pad_rows(w.W0[256:640]),
            v1=w.V1.to(dev).half().contiguous(),
            v2=w.V2.to(dev).half().contiguous(),
            v0=w.V0.to(dev).half().contiguous(),
            b0=w.b0.to(dev).float().contiguous(),
            c0=w.c0.to(dev).float().contiguous(),
        )
        self.C = w.C
        self._compiled = {}  # keyed by argument shapes: compiled kernels are shape-specialised
        self._dbg = torch.zeros(128, dtype=torch.int64, device=dev)
        # activation-saving outputs (unused here: save_act=False); tile-blocked layout, see cute_block_fwd.ilv
        self._nosave = (torch.zeros(1, 9 * w.H // 8, 128, 8, device=dev, dtype=torch.float16),
                        torch.zeros(1, 2 * w.H // 8, 128, 8, device=dev, dtype=torch.float16),
                        torch.zeros(1, 9 * w.C, device=dev, dtype=torch.float16))
        self.num_ctas = torch.cuda.get_device_properties(dev).multi_processor_count

    def prepare_topology(self, edge_index):
        """Tile packing + packed src/tgt; depends only on the neighbour list. One cache entry
        per device shared by all blocks (layers), hit when the edge_index content is equal
        (torch.equal: robust to new tensors carrying the same neighbour list; in MD the list
        is rebuilt every few steps while wigner / radial change every step)."""
        hit = _TOPO_CACHE.get(self.device)
        ep = _TOPO_EPOCH[0]
        if hit is not None and ep is not None and len(hit) > 4 and hit[4] == ep:
            self._topo = hit[1]      # caller-declared epoch: no content check, no sync
            return hit[1]
        if hit is not None and ep is None:
            # fast path, no device sync: the very tensor seen last time, unmodified
            # (all layers of one model call share it)
            if hit[2] is edge_index and hit[3] == edge_index._version:
                self._topo = hit[1]
                return hit[1]
            if hit[0].shape == edge_index.shape and torch.equal(hit[0], edge_index):   # syncs once
                _TOPO_CACHE[self.device] = (hit[0], hit[1], edge_index, edge_index._version, None)
                self._topo = hit[1]
                return hit[1]
        dev = self.device
        perm, slot, tnodes = pack_node_tiles(edge_index[1])
        pc = perm.clamp_min(0).to(dev)
        padm = (perm >= 0).to(dev)
        topo = dict(pc=pc, padm=padm, slot=slot.to(dev).contiguous(),
                    tile_nodes=tnodes.to(dev).contiguous(), perm=perm.to(dev))
        topo["src"] = self._pack(topo, edge_index[0]).to(torch.int32)
        topo["tgt"] = self._pack(topo, edge_index[1]).to(torch.int32)
        _TOPO_CACHE[self.device] = (edge_index.detach().clone(), topo, edge_index, edge_index._version, ep)
        self._topo = topo
        return topo

    @staticmethod
    def _pack(topo, t):
        o = t.index_select(0, topo["pc"])
        if "padz" not in topo:
            topo["padz"] = ~topo["padm"]
        return o.masked_fill_(topo["padz"].view(-1, *([1] * (o.dim() - 1))), 0)

    def prepare_graph(self, edge_index, wigner, wigner_inv_env, radial):
        """Per-call packed inputs (topology cached, see prepare_topology)."""
        topo = self.prepare_topology(edge_index)
        E = edge_index.shape[1]
        g = dict(topo)
        pc = topo["pc"]
        # padding slots: only Dinv must be zero (it is the coefficient of the node reduction in the
        # forward and of dv in the backward, so padding edges contribute nothing anywhere); D and
        # radial padding rows just repeat edge 0 (finite) -> no masked_fill for them
        g.update(d=wigner.reshape(E, 81).float().index_select(0, pc),
                 r=radial.half().index_select(0, pc),
                 dinv=self._pack(topo, wigner_inv_env.reshape(E, 81).float()))
        return g

    def __call__(self, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
        g = graph if graph is not None else self.prepare_graph(edge_index, wigner, wigner_inv_env, radial)
        out = torch.zeros(x.shape[0], 9, self.C, device=self.device)
        wt = self.weights
        args = [wt[k] for k in ("wg", "w1", "w2", "ws", "v1", "v2", "v0", "b0", "c0")]
        args += [x.half().contiguous(), g["src"], g["tgt"], g["d"], g["r"], g["dinv"],
                 g["slot"], g["tile_nodes"], out, self._dbg, *self._nosave]
        cu = [from_dlpack(a, assumed_align=16) for a in args] + [self.num_ctas]
        key = tuple(tuple(a.shape) for a in args)
        if key not in self._compiled:
            self._compiled[key] = cute.compile(block_fwd_host, *cu)
        self._compiled[key](*cu)
        return out


# ============================== forward + backward ==============================

def _ilv_alloc(E, ncols, dtype, dev, vec_bytes=16):
    """tile-blocked edge-interleaved buffer (E/128, ncols/v, 128, v) (see cute_block_fwd.ilv);
    uninitialised: every user below overwrites it completely (zero-filling GBs costs ms)"""
    v = vec_bytes // torch.empty(0, dtype=dtype).element_size()
    return torch.empty((E + 127) // 128, ncols // v, 128, v, device=dev, dtype=dtype)


def _block_diag_mask(dev):
    m = torch.zeros(9, 9, device=dev)
    for lo, hi in ((0, 1), (1, 4), (4, 9)):
        m[lo:hi, lo:hi] = 1.0
    return m.view(81)


class FusedEdgeBlock(FusedEdgeBlockFwd):
    """Fused forward + backward of one UMA-s Edgewise block, usable with torch.autograd:

        blk = FusedEdgeBlock(EdgeBlockWeights.from_edgewise(edgewise))
        out = blk.apply(x, edge_index, wigner, wigner_inv_env, radial)   # differentiable in
        out.backward(g)                                    # x, wigner, wigner_inv_env, radial

    Weights are frozen (no weight gradients). Backward = cute_block_bwd_dz (dOut -> dh),
    cute_block_bwd_da (dh -> da) and node_bwd (Triton: dx, dD, dradial, dDinv); deterministic.
    dOut is cast to FP16 for the tensor-core part (scale it if gradients are tiny).
    """

    def __init__(self, w: EdgeBlockWeights, device="cuda"):
        super().__init__(w, device)
        dev = self.device

        def pad256(m):
            o = torch.zeros(256, m.shape[1], device=dev, dtype=torch.float16)
            o[: m.shape[0]] = m.to(dev).half()
            return o
        V1t, V2t, V0t = w.V1.T.to(dev), w.V2.T.to(dev), w.V0.T.to(dev)
        self.b_dz = [pad256(V1t[:256]), pad256(V1t[256:]), pad256(V2t[:128]), pad256(V2t[128:]),
                     pad256(V0t[:256]), pad256(V0t[256:])]
        Wt = (w.W0.T.to(dev), w.W1.T.to(dev), w.W2.T.to(dev))
        first = (0, 3, 7)
        self.b_da = []
        for R in range(9):
            m = 0 if R < 3 else (1 if R < 7 else 2)
            r = R - first[m]
            self.b_da.append(Wt[m][256 * r: 256 * (r + 1)].half().contiguous())
        self.H = w.H
        self._kern = {}
        register_block(self)   # eagerly: registry side effects inside torch.compile tracing are lost

    def _run(self, name, host, tensors, *const):
        cu = [from_dlpack(t, assumed_align=16) for t in tensors] + [self.num_ctas]
        key = (name,) + tuple(tuple(t.shape) for t in tensors) + const
        if key not in _KERNELS:            # shared by all blocks: weights are kernel arguments
            _KERNELS[key] = cute.compile(host, *cu, *const)
        _KERNELS[key](*cu)

    def apply(self, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
        return _FusedEdgeBlockFn.apply(x, wigner, wigner_inv_env, radial, self, edge_index, graph)

    def op(self, x, edge_index, wigner, wigner_inv_env, radial):
        """same as apply, through the torch.library custom op (usable inside torch.compile)"""
        return torch.ops.dynamis.uma_edge_block(x, edge_index, wigner, wigner_inv_env, radial, self.block_id)


def _fwd_impl(blk, x, edge_index, wigner, wigner_inv_env, radial, graph=None):
    """forward with activation saving -> (out, state for _bwd_impl)"""
    from dynamis_model.nnp.uma_fused.cute_block_fwd import block_fwd_host as fwd_host
    g = graph if graph is not None else blk.prepare_graph(edge_index, wigner, wigner_inv_env, radial)
    dev, H, C = blk.device, blk.H, blk.C
    Ep = g["slot"].numel()
    save = (_ilv_alloc(Ep, 9 * H, torch.float16, dev), _ilv_alloc(Ep, 2 * H, torch.float16, dev),
            torch.empty(Ep, 9 * C, device=dev, dtype=torch.float16))
    out = torch.zeros(x.shape[0], 9, C, device=dev)
    wt = blk.weights
    args = [wt[k] for k in ("wg", "w1", "w2", "ws", "v1", "v2", "v0", "b0", "c0")]
    args += [x.detach().half().contiguous(), g["src"], g["tgt"], g["d"], g["r"], g["dinv"],
             g["slot"], g["tile_nodes"], out, blk._dbg, *save]
    blk._run("fwd_save", fwd_host, args, 0, True)
    state = dict(g=g, save=save, x=x.detach(),
                 shapes=(wigner.shape, wigner_inv_env.shape, radial.shape, edge_index.shape[1]))
    return out, state


def _bwd_impl(blk, state, dOut):
    """-> (dx, d wigner, d wigner_inv_env, d radial)"""
    from dynamis_model.nnp.uma_fused.cute_block_bwd_dz import DH_COLS, bwd_dz_host
    from dynamis_model.nnp.uma_fused.cute_block_bwd_da import DY_COLS, bwd_da_host
    from dynamis_model.nnp.uma_fused.node_bwd import build_csr, node_bwd
    g, (sz, sg, sv), x = state["g"], state["save"], state["x"]
    dev, H = blk.device, blk.H
    Ep = g["slot"].numel()
    dOut = dOut.contiguous().float()
    dh = _ilv_alloc(Ep, DH_COLS, torch.float16, dev)
    dg = _ilv_alloc(Ep, 2 * H, torch.float32, dev)
    blk._run("bwd_dz", bwd_dz_host, blk.b_dz + [dOut.half(), g["tgt"], g["dinv"], sz, sg, dh, dg], 0)
    da = _ilv_alloc(Ep, DY_COLS, torch.float16, dev, vec_bytes=32)
    blk._run("bwd_da", bwd_da_host, blk.b_da + [dh, g["tgt"], da], 0)
    topo = blk._topo if getattr(blk, "_topo", None) is not None and blk._topo["perm"] is g["perm"] else g
    if "csr" not in topo:
        topo["csr"] = build_csr(g["src"], g["tgt"], g["perm"] >= 0, x.shape[0])
    if "orig" not in topo:
        topo["orig"] = g["perm"].to(torch.int32).contiguous()
    ws, wis, rs, E = state["shapes"]
    # per-edge outputs written straight into the original edge order (no unpack pass)
    dx, drad, ddp, ddinv = node_bwd(x.float().contiguous(), g["d"], da, g["r"], topo["csr"], dOut, sv,
                                    orig=topo["orig"], num_out=E)
    bd = _block_diag_mask(dev) > 0     # off-block entries are structurally zero (and unset)
    dD = torch.where(bd, ddp.sum(1), 0.0).view(ws)
    dDinv = torch.where(bd, ddinv, 0.0).view(wis)
    return dx.to(x.dtype), dD, dDinv, drad.view(rs)


class _FusedEdgeBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wigner, wigner_inv_env, radial, blk, edge_index, graph):
        out, ctx.state = _fwd_impl(blk, x, edge_index, wigner, wigner_inv_env, radial, graph)
        ctx.blk = blk
        return out

    @staticmethod
    def backward(ctx, dOut):
        return _bwd_impl(ctx.blk, ctx.state, dOut) + (None, None, None)


# ---------------- torch.library custom ops (opaque to torch.compile) ----------------
# Packed sizes are data dependent, so the saved activations are not op outputs: the forward
# op stashes its state on the block and the backward op consumes it (one forward per block
# between backwards -- true for inference/MD; not for activation checkpointing).
_REGISTRY = []


def register_block(blk):
    blk.block_id = len(_REGISTRY)
    _REGISTRY.append(blk)
    return blk.block_id


@torch.library.custom_op("dynamis::uma_edge_block", mutates_args=())
def uma_edge_block(x: torch.Tensor, edge_index: torch.Tensor, wigner: torch.Tensor,
                   wigner_inv_env: torch.Tensor, radial: torch.Tensor, block_id: int) -> torch.Tensor:
    blk = _REGISTRY[block_id]
    fwd = getattr(blk, "fwd_impl", None) or _fwd_impl     # subclasses (fused_block_v3) plug in their path
    out, blk._stash = fwd(blk, x, edge_index, wigner, wigner_inv_env, radial)
    return out


@uma_edge_block.register_fake
def _(x, edge_index, wigner, wigner_inv_env, radial, block_id):
    return x.new_empty(x.shape[0], 9, x.shape[2], dtype=torch.float32)


@torch.library.custom_op("dynamis::uma_edge_block_bwd", mutates_args=())
def uma_edge_block_bwd(dout: torch.Tensor, x: torch.Tensor, wigner: torch.Tensor, wigner_inv_env: torch.Tensor,
                       radial: torch.Tensor, block_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                     torch.Tensor]:
    blk = _REGISTRY[block_id]
    state, blk._stash = blk._stash, None
    assert state is not None, "uma_edge_block backward without a pending forward"
    bwd = getattr(blk, "bwd_impl", None) or _bwd_impl
    return bwd(blk, state, dout)


@uma_edge_block_bwd.register_fake
def _(dout, x, wigner, wigner_inv_env, radial, block_id):
    return (torch.empty_like(x), torch.empty_like(wigner), torch.empty_like(wigner_inv_env),
            torch.empty_like(radial))


def _setup_context(ctx, inputs, output):
    x, edge_index, wigner, wigner_inv_env, radial, block_id = inputs
    ctx.save_for_backward(x, wigner, wigner_inv_env, radial)
    ctx.block_id = block_id


def _backward(ctx, dout):
    x, wigner, wigner_inv_env, radial = ctx.saved_tensors
    dx, dw, dwi, dr = uma_edge_block_bwd(dout, x, wigner, wigner_inv_env, radial, ctx.block_id)
    return dx, None, dw, dwi, dr, None


uma_edge_block.register_autograd(_backward, setup_context=_setup_context)
