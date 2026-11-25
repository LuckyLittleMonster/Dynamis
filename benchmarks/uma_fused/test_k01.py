"""K01 (k01_cute) vs K0r + K1: zp / g compare, repro, timing.
    python benchmarks/uma_fused/test_k01.py --capture $UMA_CAP2K --layer 1 [--ctas 1] [--no-time]
"""
import argparse, os
import torch, torch.nn.functional as F
import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad
from dynamis_model.nnp.uma_fused.fused_block_v3 import _tile_count
from dynamis_model.nnp.uma_fused import k0r_cute as KC
from dynamis_model.nnp.uma_fused import k01_cute as K01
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


def cmp(name, got, ref, real=None):
    g, r = got.float(), ref.float()
    if real is not None:
        g, r = g[real], r[real]
    nd = (g != r).sum().item()
    rel = ((g - r).norm() / r.norm()).item()
    print(f"  {name}: rel {rel:.2e} max abs {(g - r).abs().max().item():.3e} diff {nd}/{g.numel()} finite {torch.isfinite(g).all().item()}")


ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=1)
ap.add_argument("--ctas", type=int, default=0)
ap.add_argument("--probe", type=int, default=0)
ap.add_argument("--no-time", action="store_true")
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
Ep = gr["slot"].numel(); nt = Ep // 128
x16 = L["x"].to(dev).half().reshape(-1, 1152).contiguous()
wp, bp = KC.permute_w(Wl, bl)
nct = args.ctas or torch.cuda.get_device_properties(0).multi_processor_count
cnt = _tile_count(gr)
src, tgt = gr["src"].contiguous(), gr["tgt"].contiguous()
A = torch.zeros(Ep, 2304, device=dev, dtype=torch.float16)
Rr = torch.zeros(Ep, 1536, device=dev, dtype=torch.float16)
KC.k0r_cute(wp, bp, h, gr["pc"], src, tgt, gr["d"], x16, A, Rr, cnt, nct, 0)
k1 = K1(w.W0, w.W1, w.W2, w.b0)
z0 = torch.zeros(nt, 144, 128, 8, device=dev, dtype=torch.float16); g0 = torch.zeros(nt, 32, 128, 8, device=dev, dtype=torch.float16)
k1(A, z0, g0)
wf, bf = K01.arrange_w(w.W0, w.b0, w.W1, w.W2)
z1 = torch.full_like(z0, float("nan")); g1 = torch.full_like(g0, float("nan"))
run = lambda: K01.k01_cute(wf, bf, Rr, src, tgt, gr["d"], x16, z1, g1, cnt, nct, args.probe)
run(); torch.cuda.synchronize()
print(f"E={E} Ep={Ep} tiles={nt} ctas={nct}")
cmp("z vs K0r+K1", z1, z0)
cmp("g vs K0r+K1", g1, g0)
z2, g2 = z1.clone(), g1.clone()
run(); torch.cuda.synchronize()
print(f"  repro z {torch.equal(z1, z2)} g {torch.equal(g1, g2)}")
if not args.no_time:
    t_k0r = ms(lambda: KC.k0r_cute(wp, bp, h, gr["pc"], src, tgt, gr["d"], x16, A, Rr, cnt, nct, 0))
    t_k0r8 = ms(lambda: KC.k0r_cute(wp, bp, h, gr["pc"], src, tgt, gr["d"], x16, A, Rr, cnt, nct, 8))
    t_k1 = ms(lambda: k1(A, z0, g0))
    t01 = ms(run)
    print(f"  today K0r {t_k0r:.3f} + K1 {t_k1:.3f} = {t_k0r + t_k1:.3f} ms | K0r-R-only {t_k0r8:.3f} + K01 {t01:.3f} = {t_k0r8 + t01:.3f} ms")
