"""NOTES_BIG: single-GPU UMA at >= 32k atoms. Stock fairchem predict (eager / compiled) on an external graph."""
import argparse, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import profile_uma_breakdown as P  # noqa
from fairchem.core import pretrained_mlip  # noqa
from fairchem.core.units.mlip_unit import InferenceSettings  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--system", default="ch4_32k_mixed")
ap.add_argument("--compile", action="store_true")
ap.add_argument("--iters", type=int, default=0)
ap.add_argument("--save", default="")
ap.add_argument("--ac", action="store_true", help="activation_checkpointing")
ap.add_argument("--i64", action="store_true", help="patch fairchem triton kernels to int64 edge offsets")
args = ap.parse_args()
if args.i64:
    from dynamis_model.nnp.uma_fused.fairchem_patches import patch_fairchem_triton_int64
    print("int64 patch rebound", patch_fairchem_triton_int64())
torch.backends.cuda.matmul.allow_tf32 = True
settings = InferenceSettings(tf32=True, merge_mole=True, compile=args.compile, activation_checkpointing=args.ac,
                             external_graph_gen=True)
pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings, device="cuda")
data = P.load_data(args.system, 6.0)
pred._lazy_init(data.clone().to("cpu"))  # MOLE merge on the real composition, without a full stock predict (its activations OOM at 64k)
ei = data.edge_index
print(f"N={data.pos.shape[0]} E={ei.shape[1]} ei dtype {ei.dtype} min {ei.min().item()} max {ei.max().item()}", flush=True)
t = time.time()
o = pred.predict(data.clone())
torch.cuda.synchronize()
print(f"predict ok {time.time()-t:.1f}s E={o['energy'].item():.6f} |F|max={o['forces'].abs().max().item():.3f} "
      f"peak mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
if args.iters:
    torch.cuda.synchronize(); t = time.time()
    for _ in range(args.iters):
        o = pred.predict(data.clone())
    torch.cuda.synchronize(); print(f"steady {(time.time()-t)/args.iters*1e3:.1f} ms")
if args.save:
    torch.save({"energy": o["energy"].detach().cpu(), "forces": o["forces"].detach().cpu()}, args.save)
