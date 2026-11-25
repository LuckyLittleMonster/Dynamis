"""NOTES_BIG: fused UMA-s (dynamis_fused.enable_fused, cap mode, custom ops) on fairchem's predict unit, single GPU,
large systems. Compares against a saved reference (big_repro.py --save) if given."""
import argparse, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import profile_uma_breakdown as P  # noqa
from fairchem.core import pretrained_mlip  # noqa
from fairchem.core.units.mlip_unit import InferenceSettings  # noqa
from dynamis_model.nnp.uma_fused.fairchem_patches import patch_fairchem_triton_int64  # noqa
from dynamis_model.nnp.uma_fused.dynamis_fused import enable_fused, new_topology  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--system", default="ch4_32k_mixed")
ap.add_argument("--compile", action="store_true")
ap.add_argument("--iters", type=int, default=0)
ap.add_argument("--ref", default="")
ap.add_argument("--save", default="")
ap.add_argument("--no-i64", action="store_true")
args = ap.parse_args()
if not args.no_i64:
    print("int64 patch rebound", patch_fairchem_triton_int64())
torch.backends.cuda.matmul.allow_tf32 = True
settings = InferenceSettings(tf32=True, merge_mole=True, compile=args.compile, activation_checkpointing=False,
                             external_graph_gen=True)
pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings, device="cuda")
data = P.load_data(args.system, 6.0)
pred._lazy_init(data.clone().to("cpu"))  # MOLE merge on the real composition, without a full stock predict (its activations OOM at 64k)
blocks = enable_fused(pred.model.module.backbone, cuda_graph="cap")
new_topology()
print(f"alloc before first predict {torch.cuda.memory_allocated()/1e9:.1f} GB")
print(f"N={data.pos.shape[0]} E={data.edge_index.shape[1]}", flush=True)
t = time.time()
try:
    o = pred.predict(data.clone())
    torch.cuda.synchronize()
except Exception:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
e, f = o["energy"].detach().double().cpu(), o["forces"].detach().double().cpu()
print(f"fused predict ok {time.time()-t:.1f}s E={e.item():.6f} |F|max={f.abs().max().item():.3f} "
      f"peak mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
print(f"alloc after first predict {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)
torch.cuda.reset_peak_memory_stats()
if args.iters:
    torch.cuda.synchronize(); t = time.time()
    for _ in range(args.iters):
        o = pred.predict(data.clone())
    torch.cuda.synchronize(); print(f"steady {(time.time()-t)/args.iters*1e3:.1f} ms")
    f2 = o["forces"].detach().double().cpu()
    print(f"bitwise reproducible {torch.equal(f, f2)}  steady peak mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
if args.ref:
    r = torch.load(args.ref)
    er, fr = r["energy"].double(), r["forces"].double()
    print(f"vs {args.ref}: E diff {(e - er).item():.4e} eV ({abs((e-er).item())/abs(er.item()):.2e} rel)  forces rel "
          f"{((f - fr).norm() / fr.norm()).item():.3e}  max abs {(f - fr).abs().max().item():.3e} eV/A")
if args.save:
    torch.save({"energy": e, "forces": f}, args.save)
