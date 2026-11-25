"""16-bit (FP16 / BF16) GEMMs for the non-edge-block parts of uma-s-1p2 (fp16 agent survey, NOTES_FP16.md).

Per-instance monkeypatches (frozen weights, cast once at patch time). Every patched Linear runs
16-bit x 16-bit operands with fp32 accumulation (cuBLAS default; reduced-precision split-K reduction disabled),
LayerNorm / SiLU / reductions / geometry stay fp32 math.

Env:
  FP16_PARTS  comma list of: rad1 (unified radial fc1 288->4x128), rad2 (radial fc2 128->128, x4),
              ede (edge_degree_embedding rad_func 288->128->128->384), node (SpectralAtomwise gate Linear +
              SO3_Linear_1/2 bmm), head (energy MLP). "all" = rad1,rad2,ede,node.
  FP16_DT     fp16 (default) | bf16
  FP16_SCALE  1: custom backward with a per-tensor power-of-two gradient scale before the 16-bit cast
              (guards FP16 dY underflow); 0 (default): plain autograd through the casts (dY rounded to 16 bit).
  FP16_EDE_LAST 1: also the EDE rad_func's last Linear (default 0: kept TF32, see NOTES_FP16 profile)
  FP16_OUT32  1: patched Linears return fp32 (16-bit operands only); 0 (default): 16-bit outputs.
"""
import os
import types

import torch
import torch.nn.functional as F

# DEFAULT (user-approved 2026-11-25): all four FP16 GEMM groups + exact fp32 l=2 Wigner. FP16_PARTS=off disables all.
_DEFAULT_PARTS = "all,wig32"
PARTS = set(p for p in os.environ.get("FP16_PARTS", _DEFAULT_PARTS).split(",") if p and p not in ("off", "none", "0"))
if "all" in PARTS:
    PARTS |= {"rad1", "rad2", "ede", "node"}
DT = {"fp16": torch.float16, "bf16": torch.bfloat16}[os.environ.get("FP16_DT", "fp16")]
SCALE = os.environ.get("FP16_SCALE", "0") == "1"
OUT32 = os.environ.get("FP16_OUT32", "0") == "1"
BWD32 = os.environ.get("FP16_BWD32", "0") == "1"   # 1: backward dX = dY16 @ W16 written fp32 (torch.mm out_dtype)
EDE_LAST = os.environ.get("FP16_EDE_LAST", "0") == "1"   # 1: EDE rad_func's last Linear (128->384) also 16-bit
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


class _Lin16Scaled(torch.autograd.Function):
    """y = x16 @ W16^T + b (16-bit out); dx = ((s*dy)16 @ W16) / s with s = 2^(10 - ceil(log2 amax|dy|))"""

    @staticmethod
    def forward(ctx, x, w16, b16):
        ctx.save_for_backward(w16)
        ctx.xdtype = x.dtype
        return F.linear(x.to(w16.dtype), w16, b16)

    @staticmethod
    def backward(ctx, dy):
        (w16,) = ctx.saved_tensors
        g = dy.float()
        amax = g.abs().amax().clamp_min(1e-30)
        s = torch.exp2(10.0 - torch.ceil(torch.log2(amax)))
        dx = torch.matmul((g * s).to(w16.dtype), w16).float() / s
        return dx.to(ctx.xdtype), None, None


class _Lin16Bwd32(torch.autograd.Function):
    """y = x16 @ W16^T + b (16-bit out, fp32 acc); dx = dy16 @ W16 with an fp32 OUTPUT (torch.mm out_dtype): the
    16-bit operand rounding equals TF32's 10-bit mantissa, only the dx store stays fp32 (as under TF32)"""

    @staticmethod
    def forward(ctx, x, w16, b16):
        ctx.save_for_backward(w16)
        sh = x.shape
        y = torch.mm(x.reshape(-1, sh[-1]).to(w16.dtype), w16.t()) + b16
        return y.view(*sh[:-1], w16.shape[0])

    @staticmethod
    def backward(ctx, dy):
        (w16,) = ctx.saved_tensors
        sh = dy.shape
        dx = torch.mm(dy.reshape(-1, sh[-1]).to(w16.dtype), w16, out_dtype=torch.float32)
        return dx.view(*sh[:-1], w16.shape[1]), None, None


def lin16(x, w16, b16):
    if BWD32:
        y = _Lin16Bwd32.apply(x, w16, b16)
    elif SCALE:
        y = _Lin16Scaled.apply(x, w16, b16)
    else:
        y = F.linear(x.to(w16.dtype), w16, b16)
    return y.float() if OUT32 else y


def _c(t):
    return t.detach().to(DT).contiguous()


# ---------------- unified radial MLP (radial fold: returns hidden h [E,128] fp32) ----------------
def _rad_forward(self, x):
    if "rad1" in PARTS:
        h_all = lin16(x, self._w1_16, self._b1_16)
    else:
        h_all = F.linear(x, self.W1_cat, self.b1_cat)
    h_per_layer = h_all.split(self.hidden_features, dim=1)
    return [self.umas_radial_mlp(h_per_layer[i], i) for i in range(self.num_layers)]


def _rad_hidden(self, h, i):
    H = self.hidden_features
    h = F.silu(F.layer_norm(h.float(), (H,), self.ln1_weight[i], self.ln1_bias[i], self.ln_eps))
    if "rad2" in PARTS:
        h = lin16(h, self._w2_16[i], self._b2_16[i])
    else:
        h = F.linear(h, self.fc2_weight[i], self.fc2_bias[i])
    return F.silu(F.layer_norm(h.float(), (H,), self.ln2_weight[i], self.ln2_bias[i], self.ln_eps))


def patch_radial(um) -> bool:
    """needs RAD_FOLD (umas_radial_mlp returns the hidden h); replaces it + forward"""
    if type(um).__name__ != "UnifiedRadialMLP" or not ({"rad1", "rad2"} & PARTS):
        return False
    um._w1_16, um._b1_16 = _c(um.W1_cat), _c(um.b1_cat)
    um._w2_16 = [_c(um.fc2_weight[i]) for i in range(um.num_layers)]
    um._b2_16 = [_c(um.fc2_bias[i]) for i in range(um.num_layers)]
    um.forward = types.MethodType(_rad_forward, um)
    um.umas_radial_mlp = types.MethodType(_rad_hidden, um)
    return True


# ---------------- edge_degree_embedding rad_func ----------------
def _radialmlp16_forward(self, x):
    h = x
    for m, (w16, b16) in zip(self.net, self._wb16):
        if isinstance(m, torch.nn.Linear) and w16 is None:   # last Linear kept TF32 (fp32 radial for ede_fused)
            h = F.linear(h.float(), m.weight, m.bias)
        elif isinstance(m, torch.nn.Linear):
            h = lin16(h, w16, b16)
        elif isinstance(m, torch.nn.LayerNorm):
            h = F.layer_norm(h.float(), m.normalized_shape, m.weight, m.bias, m.eps)
        else:
            h = m(h)
    return h.float()


def patch_ede_radial(ede) -> bool:
    if "ede" not in PARTS:
        return False
    rf = ede.rad_func
    rf._wb16 = [(_c(m.weight), _c(m.bias)) if isinstance(m, torch.nn.Linear) else (None, None) for m in rf.net]
    if not EDE_LAST:   # ede_fused reads fp32 radial / writes fp32 d radial: a 16-bit last layer costs 2 cast passes
        rf._wb16[-1] = (None, None)
    rf.forward = types.MethodType(_radialmlp16_forward, rf)
    return True


# ---------------- node: SpectralAtomwise (gate Linear + SO3 linears) ----------------
def _so3_16_forward(self, x):
    w = torch.index_select(self._w16, 0, self.expand_index)          # [9, Cout, Cin]
    out = torch.bmm(x.to(DT).transpose(0, 1), w.transpose(1, 2))   # [9, N, Cout], fp32 accumulate
    out = out.transpose(0, 1).float().contiguous()
    out[:, 0:1, :] = out.narrow(1, 0, 1) + self.bias.view(1, 1, self.out_features)
    return out


def _spectral16_forward(self, x):
    lin0 = self.scalar_mlp[0]
    g = lin16(x[:, 0, :], self._g16w, self._g16b).float()
    gating_scalars = self.scalar_mlp[1:](g).unsqueeze(1)
    x = self.so3_linear_1(x)
    x = self.act(gating_scalars, x)
    return self.so3_linear_2(x)


def patch_node(aw) -> bool:
    if "node" not in PARTS or type(aw).__name__ != "SpectralAtomwise":
        return False
    lin0 = aw.scalar_mlp[0]
    aw._g16w, aw._g16b = _c(lin0.weight), _c(lin0.bias)
    for s in (aw.so3_linear_1, aw.so3_linear_2):
        s._w16 = _c(s.weight)
        s.forward = types.MethodType(_so3_16_forward, s)
    aw.forward = types.MethodType(_spectral16_forward, aw)
    return True


def apply_all(pred_or_backbone) -> list:
    bb = getattr(pred_or_backbone, "model", None)
    bb = bb.module.backbone if bb is not None else pred_or_backbone
    done = []
    if patch_radial(bb._unified_radial_mlp):
        done.append("rad1" if "rad1" in PARTS else "")
        done.append("rad2" if "rad2" in PARTS else "")
    if patch_ede_radial(bb.edge_degree_embedding):
        done.append("ede")
    if "node" in PARTS:
        assert all(patch_node(b.atom_wise) for b in bb.blocks)
        done.append("node")
    if patch_wigner_l2_fp64():
        done.append("wig64")
    elif patch_wigner_l2_fp32():
        done.append("wig32" if "wig32" in PARTS else "wig32i")
    return [d for d in done if d] + [f"dt={DT}", f"scale={SCALE}", f"out32={OUT32}", f"bwd32={BWD32}"]


# ---------------- accuracy probe: l=2 Wigner einsum without TF32 ----------------
def _wigner_l2_fp64(q, C_l2):
    """fairchem quaternion_to_wigner_d_l2_einsum, contraction in fp64 (under allow_tf32 the [E,256]x[256,25] einsum
    runs as a TF32 GEMM -> D(l=2) entries carry ~1e-3 relative error)"""
    C = C_l2.to(dtype=torch.float64, device=q.device)
    qd = q.double()
    q2 = qd.unsqueeze(-1) * qd.unsqueeze(-2)
    q4 = q2.unsqueeze(-1).unsqueeze(-1) * q2.unsqueeze(-3).unsqueeze(-3)
    return torch.einsum("nabcd,ijabcd->nij", q4, C).to(q.dtype)


def patch_wigner_l2_fp64() -> bool:
    if "wig64" not in PARTS:
        return False
    import fairchem.core.models.uma.common.quaternion.wigner_d_hybrid as wh
    wh.quaternion_to_wigner_d_l2_einsum = _wigner_l2_fp64
    return True


# ---------------- exact fp32 l=2 Wigner (default): no GEMM -> no TF32 ----------------
# D[n,i,j] = sum_{abcd} C[i,j,a,b,c,d] q_a q_b q_c q_d. Only 35 distinct degree-4 monomials: fold C over index
# permutations (in fp64, once) -> C35 [35, 25]; D = sum_k m_k * C35[k] as a broadcast-multiply + sum (pointwise
# reduction under inductor: plain fp32 FMAs, never a TF32 matmul). Autograd gives the exact fp32 backward.
import itertools as _it
import math as _math
from collections import Counter as _Counter
_COMBOS = list(_it.combinations_with_replacement(range(4), 4))          # 35 sorted (a<=b<=c<=d)
_MULT = [_math.factorial(4) // _math.prod(_math.factorial(v) for v in _Counter(c).values()) for c in _COMBOS]
_PERMS = list(_it.permutations(range(4)))


def _wigner_l2_fp32(q, C_l2):
    # symmetrise C over the 24 index permutations in fp64 on device (traceable, tiny), then
    # D = sum_k mult_k * Csym[:, :, combo_k] * monomial_k: pure pointwise fp32 (no matmul -> no TF32;
    # no gather -> deterministic backward). Fully fused by inductor.
    C = C_l2.to(dtype=torch.float64, device=q.device).reshape(25, 4, 4, 4, 4)
    Cs = sum(C.permute(0, p[0] + 1, p[1] + 1, p[2] + 1, p[3] + 1) for p in _PERMS) / 24.0
    qc = q.unbind(-1)
    D = None
    for k, (a, b, c, d) in enumerate(_COMBOS):
        coef = (Cs[:, a, b, c, d] * _MULT[k]).to(q.dtype)                    # [25]
        t = (qc[a] * qc[b] * qc[c] * qc[d]).unsqueeze(-1) * coef
        D = t if D is None else D + t
    return D.view(-1, 5, 5)


def patch_wigner_l2_fp32() -> bool:
    """wig32 (default): hand-written Triton fwd/bwd custom op (wigner_l2.py). wig32i: the inductor-generated 35-term
    version above (same accuracy, but +1.8 ms at 16k: inductor's forward kernel took 1.64 ms, backward 0.90 ms)."""
    if "wig32" in PARTS:
        from dynamis_model.nnp.uma_fused.wigner_l2 import quaternion_to_wigner_d_l2_triton as fn
    elif "wig32i" in PARTS:
        fn = _wigner_l2_fp32
    else:
        return False
    import fairchem.core.models.uma.common.quaternion.wigner_d_hybrid as wh
    wh.quaternion_to_wigner_d_l2_einsum = fn
    return True
