"""fp32ref agent: fairchem uma-s-1p2 eager reference (true FP32: TF32 off everywhere; optional FP64) on the
mixed equilibrated data, external graph from radius_graph_pbc_cuda with +cell_offsets (profile_uma_breakdown.load_data).
usage: python make_ref_mixed.py <system> <out.npz> [fp32|fp64]
Atom order = file order (= dist_bench --dump vid order)."""
import sys
import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
import os  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import profile_uma_breakdown as P  # noqa: E402


def load(system, compile_, tf32=True):
    """fairchem uma-s-1p2 predict unit (external graph) + the system's AtomicData (was e2e_forces.load)"""
    from fairchem.core import pretrained_mlip
    from fairchem.core.units.mlip_unit import InferenceSettings
    settings = InferenceSettings(tf32=tf32, merge_mole=True, compile=compile_, activation_checkpointing=False,
                                 external_graph_gen=True)
    pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings, device="cuda")
    data = P.load_data(system, 6.0)
    pred.predict(data.clone().to("cpu"))  # lazy init (merge)
    return pred, data


system, out = sys.argv[1], sys.argv[2]
prec = sys.argv[3] if len(sys.argv) > 3 else "fp32"
if prec == "fp32":
    pred, data = load(system, False, tf32=False)
else:   # fp64 / fp32gen: fairchem GENERAL backend (the fast-GPU backend has fp32-only Triton Wigner kernels)
    from fairchem.core import pretrained_mlip
    from fairchem.core.units.mlip_unit import InferenceSettings
    import profile_uma_breakdown as P
    st = InferenceSettings(tf32=False, merge_mole=True, compile=False, activation_checkpointing=False,
                           external_graph_gen=True, execution_mode="general",
                           base_precision_dtype=torch.float64 if prec == "fp64" else torch.float32)
    pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=st, device="cuda")
    data = P.load_data(system, 6.0)
    if prec == "fp64":
        data.pos, data.cell, data.cell_offsets = data.pos.double(), data.cell.double(), data.cell_offsets.double()
    pred.predict(data.clone().to("cpu"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if prec == "fp64":
    pred.model.double()

    def _dbl(o, depth=0):   # non-buffer tensors (backbone.wigner_data: coeffs, U_blocks) -> fp64
        if isinstance(o, torch.Tensor):
            return o.double() if o.is_floating_point() else o
        if depth > 4:
            return o
        if isinstance(o, dict):
            return {k: _dbl(v, depth + 1) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return type(o)(_dbl(v, depth + 1) for v in o)
        if hasattr(o, "__dict__") and not isinstance(o, (torch.nn.Module, type)):
            for k, v in vars(o).items():
                try:
                    setattr(o, k, _dbl(v, depth + 1))
                except Exception:
                    pass
        return o
    for m in pred.model.modules():
        if hasattr(m, "wigner_data"):
            _dbl(m.wigner_data)
            print("wigner_data ->", {k: getattr(v, "dtype", type(v).__name__) for k, v in vars(m.wigner_data).items()})
    data.pos = data.pos.double()
    data.cell = data.cell.double()
    data.cell_offsets = data.cell_offsets.double()
    torch.set_default_dtype(torch.float64)
o = pred.predict(data.clone())
o2 = pred.predict(data.clone())
F = o["forces"].detach().double().cpu().numpy()
F2 = o2["forces"].detach().double().cpu().numpy()
e = o["energy"].detach()
print(system, prec, "E", repr(e.double().item()), "dtype", e.dtype, "forces dtype", o["forces"].dtype,
      "run-to-run forces rel", np.linalg.norm(F2 - F) / np.linalg.norm(F),
      "dE", o2["energy"].double().item() - e.double().item(), "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
np.savez(out, forces=F, energy=e.double().item(), pos=data.pos.double().cpu().numpy())
