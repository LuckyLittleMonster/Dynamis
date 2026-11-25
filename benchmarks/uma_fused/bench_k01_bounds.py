"""K01 budget probes (NOTES_K01.md): what removing the A round trip can buy with today's K0r / K1.
    python benchmarks/uma_fused/bench_k01_bounds.py --capture $UMA_CAP16K --layer 2
K0r: probe 0 (A to HBM) vs probe 2 (A stores aimed at one row per tile -> L2 only, same instruction count).
K1: A cold (full [Ep,2304]) vs K1_AMOD=G (tile t reads A rows of tile t % G -> L2 resident), per segment.
"""
import argparse, os
import torch, torch.nn.functional as F
import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad
from dynamis_model.nnp.uma_fused.fused_block_v3 import _tile_count
from dynamis_model.nnp.uma_fused import k0r_cute as KC
from dynamis_model.nnp.uma_fused.k1_conv1 import K1


def ms(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) / iters)
    return best


ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=2)
ap.add_argument("--amod", type=int, default=152)
ap.add_argument("--skip-k0r", action="store_true")
ap.add_argument("--skip-k1", action="store_true")
ap.add_argument("--probes", default="0,2")
args = ap.parse_args()
dev = "cuda"
g = torch.load(os.path.join(args.capture, "graph.pt"))
L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
ei = g["edge_index"].to(dev)
E = ei.shape[1]
torch.manual_seed(1)
Wl = torch.randn(1536, 128, device=dev) / 11.3
bl = torch.randn(1536, device=dev) * 0.1
h = F.silu(torch.randn(E, 128, device=dev)).contiguous()
blk = FusedEdgeBlockRad(w, Wl, bl, dev)
gr = blk.prepare_graph(ei, g["wigner"].to(dev), g["wigner_inv_env"].to(dev))
Ep = gr["slot"].numel()
nt = Ep // 128
x16 = L["x"].to(dev).half().reshape(-1, 1152).contiguous()
wp, bp = KC.permute_w(Wl, bl)
nct = torch.cuda.get_device_properties(0).multi_processor_count
A = torch.zeros(Ep, 2304, device=dev, dtype=torch.float16)
Rr = torch.empty(Ep, 1536, device=dev, dtype=torch.float16)
cnt = _tile_count(gr)
src, tgt = gr["src"].contiguous(), gr["tgt"].contiguous()
print(f"E={E} Ep={Ep} tiles={nt}")
if not args.skip_k0r:
    for pr in map(int, args.probes.split(",")):
        t = ms(lambda: KC.k0r_cute(wp, bp, h, gr["pc"], src, tgt, gr["d"], x16, A, Rr, cnt, nct, pr))
        t0 = ms(lambda: KC.k0r_cute(wp, bp, h, gr["pc"], src, tgt, gr["d"], x16, A, None, cnt, nct, pr))
        print(f"K0r probe {pr}: save R {t:.3f} ms, no save {t0:.3f} ms")
if args.skip_k1:
    raise SystemExit
KC.k0r_cute(wp, bp, h, gr["pc"], src, tgt, gr["d"], x16, A, Rr, cnt, nct, 0)
save_z = torch.empty(nt, 144, 128, 8, device=dev, dtype=torch.float16)
save_g = torch.empty(nt, 32, 128, 8, device=dev, dtype=torch.float16)
k1 = K1(w.W0, w.W1, w.W2, w.b0)
segs = list(k1.segs); wds = list(k1.wd)
names = ("gate", "z0", "m1", "m2")
for amod in (0, args.amod):
    os.environ["K1_AMOD"] = str(amod)
    k1.segs, k1.wd = segs, wds
    tot = ms(lambda: k1(A, save_z, save_g))
    per = []
    for i in range(4):
        k1.segs, k1.wd = [segs[i]], [wds[i]]
        per.append(ms(lambda: k1(A, save_z, save_g)))
    k1.segs, k1.wd = segs, wds
    print(f"K1 AMOD={amod}: total {tot:.3f} ms | " + " ".join(f"{n} {p:.3f}" for n, p in zip(names, per)))
