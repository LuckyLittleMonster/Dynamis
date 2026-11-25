"""profile the fold forward (eager op path) kernels: RAD_FWD=gemm|k0rc python prof_k0r_fwd.py --capture $UMA_CAP16K"""
import argparse, os
import torch, torch.nn.functional as F
import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--layer", type=int, default=2)
args = ap.parse_args(); dev = "cuda"
g = torch.load(os.path.join(args.capture, "graph.pt")); L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
ei = g["edge_index"].to(dev); E = ei.shape[1]; torch.manual_seed(1)
Wl = torch.randn(1536, 128, device=dev) / 11.3; bl = torch.randn(1536, device=dev) * 0.1
h = F.silu(torch.randn(E, 128, device=dev)).contiguous()
blk = FusedEdgeBlockRad(w, Wl, bl, dev)
wg, wi = g["wigner"].to(dev), g["wigner_inv_env"].to(dev)
gr = blk.prepare_graph(ei, wg, wi)
x = L["x"].to(dev)
with torch.no_grad():
    for _ in range(3): blk(x, ei, wg, wi, h, graph=gr)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(10): blk(x, ei, wg, wi, h, graph=gr)
        torch.cuda.synchronize()
for e in p.key_averages():
    if e.device_type.name == "CUDA" or True:
        t = getattr(e, "device_time_total", 0) or getattr(e, "cuda_time_total", 0)
        if t > 0: print(f"{t/10/1000:8.3f} ms  {e.key[:90]}")
