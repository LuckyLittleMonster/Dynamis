"""Deterministic replacements for ops whose (inductor-)generated backward uses fp32 atomics (NOTES_DET.md).

pos_diff(pos, src, tgt) = pos[src] - pos[tgt]   [E, 3]
    Forward bitwise equal to the plain indexing expression. Backward dpos = scatter(+g at src, -g at tgt) is done
    with aten index_put_(accumulate=True) under torch's deterministic mode (sort-based, fixed order) instead of
    inductor's atomic_add scatter: the plain expression made the FORCES of a compiled UMA model non-reproducible
    (~1e-4 rel, call to call: the per-edge gradients are large and cancel in the per-atom sum).
    Custom op (opaque to dynamo/inductor) -> works under torch.compile(fullgraph) and inside CUDA-graph capture.
"""
import torch


@torch.library.custom_op("dynamis::pos_diff", mutates_args=())
def pos_diff(pos: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return pos.index_select(0, src) - pos.index_select(0, tgt)


@pos_diff.register_fake
def _(pos, src, tgt):
    return pos.new_empty(src.shape[0], pos.shape[1])


@torch.library.custom_op("dynamis::pos_diff_bwd", mutates_args=())
def pos_diff_bwd(g: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor, n: int) -> torch.Tensor:
    idx = torch.cat((src, tgt))
    val = torch.cat((g, -g))
    out = g.new_zeros(n, g.shape[1])
    prev, prev_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        out.index_put_((idx,), val, accumulate=True)   # deterministic (sorted) accumulation
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=prev_warn)
    return out


@pos_diff_bwd.register_fake
def _(g, src, tgt, n):
    return g.new_empty(n, g.shape[1])


def _setup(ctx, inputs, output):
    pos, src, tgt = inputs
    ctx.save_for_backward(src, tgt)
    ctx.n = pos.shape[0]


def _bwd(ctx, g):
    src, tgt = ctx.saved_tensors
    return pos_diff_bwd(g.contiguous(), src, tgt, ctx.n), None, None


pos_diff.register_autograd(_bwd, setup_context=_setup)


# ------------------------------------------------------------------------------------------ GateActivation
def _gate_forward_det(self, gating_scalars, input_tensors):
    """fairchem GateActivation.forward with the per-l gate expansion written as expand + cat of contiguous runs
    instead of index_select(dim=1, expand_index): same values; the backward is then a plain (deterministic) sum
    instead of an index_add over the 8 m-components (inductor: fp32 atomic_add, non-reproducible forces)."""
    g = self.gate_act(gating_scalars).view(gating_scalars.shape[0], self.lmax, self.num_channels)
    g = torch.cat([g.narrow(1, i, 1).expand(-1, n, -1) for i, n in self._det_runs], dim=1)
    s, v = input_tensors.split((1, input_tensors.shape[1] - 1), 1)
    return torch.cat((self.scalar_act(s), v * g), dim=1)


def patch_gate_activations(root: torch.nn.Module) -> int:
    """patch every fairchem GateActivation under root whose expand_index is made of contiguous runs; returns count"""
    import types
    n = 0
    for m in root.modules():
        if type(m).__name__ != "GateActivation" or getattr(m, "_det_runs", None) is not None:
            continue
        idx = m.expand_index.tolist()
        runs = []
        for i in idx:
            if runs and runs[-1][0] == i:
                runs[-1][1] += 1
            else:
                runs.append([i, 1])
        if len({r[0] for r in runs}) != len(runs):   # not contiguous runs (m_prime layouts): keep fairchem's
            continue
        m._det_runs = [tuple(r) for r in runs]
        m.forward = types.MethodType(_gate_forward_det, m)
        n += 1
    return n
