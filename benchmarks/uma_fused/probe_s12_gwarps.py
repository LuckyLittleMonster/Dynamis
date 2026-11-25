"""s12: co-residency / overlap probe for a fused S1+S2 kernel, inside ONE kernel: the S1 kernel gets S1M_GW extra
'G' warps per block that do the GEMM side's memory work of a 1-CTA 128-edge-tile design (per half tile: 1.15 MB of the
weight set streamed L2 -> SMEM by cp.async.bulk into a S1M_GNST x 16 KB mbarrier ring + 295 KB of da written to HBM).
S1M_GMODE 1 = S1 warps only, 2 = G warps only, 3 = both (same block shape / SMEM -> same 2 blocks/SM).
    TILE_LOCAL=1 S1M_DHP=1 S1M_ABL=4 S1M_GW=2 S1M_MAXREG=128 S1M_GMODE=3 python benchmarks/uma_fused/probe_s12_gwarps.py --capture $UMA_CAP16K
"""
import argparse
import ctypes
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import prepare  # noqa: E402
from test_split_bwd import forward_saves, timeit  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
import dynamis_model.nnp.uma_fused.split_s1_mma as s1m  # noqa: E402
from dynamis_model.nnp.uma_fused.split_s1 import S1Weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=1)
args = ap.parse_args()
dev = "cuda"
inp, _, _, E, Ep = prepare(args.capture, args.layer, 0, no_ref=True, save=False)
L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
x = L["x"].to(dev).float().contiguous()
N = x.shape[0]
torch.manual_seed(0)
dOut = torch.randn(N, 9, w.C, device=dev)
orig = inp["_perm"].to(dev).to(torch.int32).contiguous()
sz, sg = forward_saves(inp, x, w, Ep)
s1w = S1Weights(w, dev)
s1w.dh_perm = True
lib = s1m._lib(True)
Wb = torch.randn(2 * 1146880 // 2 + 1024, device=dev).half()
nblk = (Ep + 63) // 64
da = torch.empty(nblk * 294912 // 2, device=dev, dtype=torch.float16)
if s1m.GW:
    lib.s1m_gset(ctypes.c_void_p(Wb.data_ptr()), ctypes.c_void_p(da.data_ptr()))
f = lambda: s1m.s1_mma(s1w, sz, sg, inp["dinv"], inp["tgt"], dOut, orig, E)
f(); torch.cuda.synchronize()
f(); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    f()
ts = [timeit(g.replay) for _ in range(5)]
env = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("S1M_"))
print(f"[{env}] S1 incl. S0 (graph) median {statistics.median(ts):.3f} (min {min(ts):.3f})", flush=True)
if s1m.GW and (s1m.GMODE & 2):
    di = da.view(torch.int32).view(nblk, 294912 // 4)
    # chunk i, thread j writes (i, j, 0, 0) at byte i*4208 + j*16 -> int index (i*4208 + j*16) / 4
    print("da check: block 0 chunk 69 j 5:", di[0, (69 * 4208 + 5 * 16) // 4: (69 * 4208 + 5 * 16) // 4 + 2].tolist(),
          " last block chunk 10 j 7:", di[-1, (10 * 4208 + 7 * 16) // 4: (10 * 4208 + 7 * 16) // 4 + 2].tolist(), flush=True)
