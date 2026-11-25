"""Least-invasive per-instance patches of fairchem UMA modules (agent A, TF32 e2e work).

patch_spectral_atomwise(m): SpectralAtomwise.forward computes the gate MLP on x.narrow(1, 0, 1)
([N, 1, C], non-contiguous); inductor lowers that Linear to a per-atom batched GEMV with the weight
expanded per atom (~2 TFLOP/s, 2.2 ms fwd at 16k). Same math on the 2-D view x[:, 0, :] ([N, C],
row stride 9*C) -> one plain GEMM; unsqueeze(1) restores [N, 1, lmax*H] for GateActivation.
"""
import types

import torch


def _spectral_atomwise_forward(self, x):
    gating_scalars = self.scalar_mlp(x[:, 0, :]).unsqueeze(1)
    x = self.so3_linear_1(x)
    x = self.act(gating_scalars, x)
    x = self.so3_linear_2(x)
    return x


def patch_spectral_atomwise(module: torch.nn.Module) -> bool:
    """patch one fairchem SpectralAtomwise instance in place; returns False for other module types"""
    if type(module).__name__ != "SpectralAtomwise":
        return False
    module.forward = types.MethodType(_spectral_atomwise_forward, module)
    return True


def _ede_forward_chunk(self, x, x_edge, scatter_target, wigner_inv_envelope):
    from dynamis_model.nnp.uma_fused.ede_fused import edge_degree_scatter_fused
    radial = self.rad_func(x_edge)
    return edge_degree_scatter_fused(x, radial, wigner_inv_envelope, scatter_target, self.m_0_num_coefficients,
                                     self.sphere_channels, self.rescale_factor)


def patch_edge_degree_embedding(module: torch.nn.Module) -> bool:
    """route one fairchem EdgeDegreeEmbedding through the fused Triton scatter (ede_fused); only for the
    UMASFastGPUBackend (L-ordered wigner_inv, m0 columns 0, 2, 6) and lmax = 2"""
    if type(module).__name__ != "EdgeDegreeEmbedding":
        return False
    backend = module.backend if isinstance(module.backend, type) else type(module.backend)
    if backend.__name__ != "UMASFastGPUBackend" or module.m_0_num_coefficients != 3:
        return False
    module.forward_chunk = types.MethodType(_ede_forward_chunk, module)
    return True


def _umas_radial_mlp_f16out(self, h, i):
    """as UnifiedRadialMLP.umas_radial_mlp, but the last Linear runs FP16 x FP16 (fp32 accumulate) and
    returns FP16 [E, 1536]: the fused edge blocks consume FP16 radial anyway (halves the fc3 write and the
    glue read). Gradient flowing back into fc3 is FP16 too (see NOTES_A step 1b)."""
    H = self.hidden_features
    h = torch.nn.functional.layer_norm(h, (H,), self.ln1_weight[i], self.ln1_bias[i], self.ln_eps)
    h = torch.nn.functional.silu(h)
    h = torch.nn.functional.linear(h, self.fc2_weight[i], self.fc2_bias[i])
    h = torch.nn.functional.layer_norm(h, (H,), self.ln2_weight[i], self.ln2_bias[i], self.ln_eps)
    h = torch.nn.functional.silu(h)
    return torch.nn.functional.linear(h.half(), self.fc3_weight[i].half(), self.fc3_bias[i].half())


def _umas_radial_mlp_hidden(self, h, i):
    """UnifiedRadialMLP.umas_radial_mlp WITHOUT the last Linear (fc3): returns the last hidden h [E, 128];
    fc3 (self.fc3_weight[i], self.fc3_bias[i]) is folded into the fused edge block (fused_block_rad, NOTES_RAD.md)."""
    H = self.hidden_features
    F = torch.nn.functional
    h = F.silu(F.layer_norm(h, (H,), self.ln1_weight[i], self.ln1_bias[i], self.ln_eps))
    h = F.linear(h, self.fc2_weight[i], self.fc2_bias[i])
    return F.silu(F.layer_norm(h, (H,), self.ln2_weight[i], self.ln2_bias[i], self.ln_eps))


def patch_unified_radial_hidden(module: torch.nn.Module) -> bool:
    """radial fold: the unified radial MLP returns per-layer h [E, 128]; every block's edge-wise op must then be a
    FusedEdgeBlockRad(..., module.fc3_weight[i], module.fc3_bias[i])"""
    if type(module).__name__ != "UnifiedRadialMLP":
        return False
    module.umas_radial_mlp = types.MethodType(_umas_radial_mlp_hidden, module)
    return True


def patch_unified_radial_f16(module: torch.nn.Module) -> bool:
    if type(module).__name__ != "UnifiedRadialMLP":
        return False
    module.umas_radial_mlp = types.MethodType(_umas_radial_mlp_f16out, module)
    return True


def _rms_sh_v2_forward(self, node_input):
    """EquivariantRMSNormArraySphericalHarmonicsV2.forward with the degree-balanced mean written as a broadcast
    multiply + sum over dim 1 instead of einsum("nic, ia -> nac") (which lowers to a [N*C, 9] x [9, 1] GEMV,
    ~0.1 TB/s); inductor fuses the new form into the reduction. Same math (fp32, different summation order)."""
    feature = node_input
    if self.centering:
        feature_l0 = feature.narrow(1, 0, 1)
        feature_l0 = feature_l0 - feature_l0.mean(dim=2, keepdim=True)
        feature = torch.cat((feature_l0, feature.narrow(1, 1, feature.shape[1] - 1)), dim=1)
    if self.normalization == "norm":
        feature_norm = feature.pow(2).sum(dim=1, keepdim=True)
    elif self.std_balance_degrees:
        feature_norm = (feature.pow(2) * self.balance_degree_weight.view(1, -1, 1)).sum(dim=1, keepdim=True)
    else:
        feature_norm = feature.pow(2).mean(dim=1, keepdim=True)
    feature_norm = torch.mean(feature_norm, dim=2, keepdim=True)
    feature_norm = (feature_norm + self.eps).pow(-0.5)
    if self.affine:
        weight = self.affine_weight.view(1, (self.lmax + 1), self.num_channels)
        weight = torch.index_select(weight, dim=1, index=self.expand_index)
        feature_norm = feature_norm * weight
    out = feature * feature_norm
    if self.affine and self.centering:
        out[:, 0:1, :] = out.narrow(1, 0, 1) + self.affine_bias.view(1, 1, self.num_channels)
    return out


def patch_rms_norm_sh(module: torch.nn.Module) -> bool:
    if type(module).__name__ != "EquivariantRMSNormArraySphericalHarmonicsV2":
        return False
    module.forward = types.MethodType(_rms_sh_v2_forward, module)
    return True


# ---------------------------------------------------------------------------------------------------------------------
# NOTES_BIG: fairchem 2.22 umas_fast_gpu Triton kernels (fairchem/core/models/uma/triton/kernels.py) index per-edge rows
# with `edge_id = tl.program_id(0)` (int32) times the row length, e.g. `gb = edge_id * 9 * C2` (2304) in
# wigner_conv1_fused_bwd_kernel -> int32 overflow for E > 2^31 / 2304 = 932k edges (~26k CH4/O2 atoms at 6 A) ->
# illegal memory access in the first backward. Other rows: E*1536 (radial, > 1.40M edges), E*1152 (> 1.86M), E*81.
# Upstream bug. Workaround: load a copy of kernels.py with `edge_id = tl.program_id(0).to(tl.int64)` and rebind the
# kernel names in the two modules that launch them (the triton_op wrappers look the kernel up as a module global at
# call time, so rebinding before the first call is enough; also works under torch.compile).
_INT64_DONE = False


def patch_fairchem_triton_int64() -> int:
    """Idempotent. Returns the number of kernel names rebound (0 if already patched / nothing to do)."""
    global _INT64_DONE
    if _INT64_DONE:
        return 0
    import hashlib
    import importlib.util
    import os
    import re
    import tempfile

    import fairchem.core.models.uma.triton.kernels as K
    src = open(K.__file__).read()
    new, n = re.subn(r"(\b\w+)\s*=\s*tl\.program_id\(0\)\s*$", r"\1 = tl.program_id(0).to(tl.int64)", src,
                     flags=re.M)
    if n == 0:
        _INT64_DONE = True
        return 0
    # triton's JIT needs a real source file (inspect.getsource): write the patched copy once per source hash
    h = hashlib.sha1(new.encode()).hexdigest()[:12]
    d = os.path.join(os.environ.get("DYNAMIS_CACHE_DIR", os.path.join(tempfile.gettempdir(), f"dynamis-{os.getuid()}")),
                     "fairchem_kernels_i64")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"kernels_i64_{h}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(new)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"_dynamis_fairchem_kernels_i64_{h}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import fairchem.core.models.uma.triton.custom_ops as CO
    import fairchem.core.models.uma.triton.fused_wigner as FW
    rebound = 0
    for m in (CO, FW):
        for name, obj in list(vars(m).items()):
            if getattr(obj, "__module__", None) == K.__name__ and hasattr(mod, name) and obj is getattr(K, name, None):
                setattr(m, name, getattr(mod, name))
                rebound += 1
    _INT64_DONE = True
    return rebound
