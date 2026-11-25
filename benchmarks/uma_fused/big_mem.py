"""NOTES_BIG: where does single-GPU predict memory go? forward hooks on backbone modules (allocated / peak)."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import profile_uma_breakdown as P  # noqa
from fairchem.core import pretrained_mlip  # noqa
from fairchem.core.units.mlip_unit import InferenceSettings  # noqa
from dynamis_model.nnp.uma_fused.fairchem_patches import patch_fairchem_triton_int64  # noqa
from dynamis_model.nnp.uma_fused.dynamis_fused import enable_fused, new_topology  # noqa
patch_fairchem_triton_int64()
system, fused = sys.argv[1], sys.argv[2] == "fused"
torch.backends.cuda.matmul.allow_tf32 = True
settings = InferenceSettings(tf32=True, merge_mole=True, compile=False, activation_checkpointing=False, external_graph_gen=True)
pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings, device="cuda")
data = P.load_data(system, 6.0)
pred.predict(data.clone().to("cpu"))
bb = pred.model.module.backbone
if fused:
    enable_fused(bb, cuda_graph="cap"); new_topology()
    pred.predict(data.clone()); torch.cuda.synchronize()
G = 1e9
def pre(name):
    def h(m, a):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        print(f"  > {name:40s} alloc {torch.cuda.memory_allocated()/G:7.2f}", flush=True)
    return h
def post(name):
    def h(m, a, o):
        torch.cuda.synchronize()
        print(f"  < {name:40s} alloc {torch.cuda.memory_allocated()/G:7.2f} peak {torch.cuda.max_memory_allocated()/G:7.2f}", flush=True)
    return h
for name, m in bb.named_children():
    if name == "blocks":
        for i, b in enumerate(m):
            for n2, m2 in b.named_children():
                m2.register_forward_pre_hook(pre(f"blocks.{i}.{n2}")); m2.register_forward_hook(post(f"blocks.{i}.{n2}"))
    else:
        m.register_forward_pre_hook(pre(name)); m.register_forward_hook(post(name))
torch.cuda.reset_peak_memory_stats()
o = pred.predict(data.clone()); torch.cuda.synchronize()
print(f"after predict alloc {torch.cuda.memory_allocated()/G:.2f}  peak since last reset {torch.cuda.max_memory_allocated()/G:.2f}")
