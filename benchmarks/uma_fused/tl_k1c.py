"""clock64 breakdown of the leader MMA warp in k1_cute_tl (copy of k1_cute + timers): cycles blocked on A full /
W full / acc acquire vs total, averaged over leader CTAs, real 16k A (layer 2).
    python benchmarks/uma_fused/tl_k1c.py --capture $UMA_CAP16K [env K1C_PROBE=...]"""
import argparse, os, sys, time
import torch
os.environ.setdefault("TILE_LOCAL", "1"); os.environ.pop("R_ILV", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_block_fwd_v3 import prepare
from _k0_gen import k0
from dynamis_model.nnp.uma_fused.k1_cute_tl import K1
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--layer", type=int, default=2)
args = ap.parse_args()
L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt")); w = {k: v.cuda() for k, v in L["weights"].items()}
inp, _, _, E, Ep = prepare(args.capture, args.layer, no_ref=True, save=True)
A = torch.empty(Ep, 2304, dtype=torch.float16, device="cuda")
k0[(Ep // 2,)](inp["x"], inp["src"], inp["tgt"], inp["d"], inp["r"], A, BE=2, SCALE=1, num_warps=2)
z, g = inp["save_z"], inp["save_g"]
k = K1(w["W0"], w["W1"], w["W2"], w["b0"])
for _ in range(3): k(A, z, g)
for rep in range(3):
    torch.cuda.synchronize(); time.sleep(0.06)
    k(A, z, g); torch.cuda.synchronize()
    d = k.dbg.view(-1, 4)[0::2].double()
    tot = d[:, 3].mean().item()
    print(f"leader MMA warp: total {tot / 1e3:.0f} kcyc; blocked on A {d[:, 0].mean().item() / tot * 100:.1f} %, "
          f"W {d[:, 1].mean().item() / tot * 100:.1f} %, acc {d[:, 2].mean().item() / tot * 100:.1f} %; "
          f"A max/min over CTAs {d[:, 0].max().item() / 1e3:.0f}/{d[:, 0].min().item() / 1e3:.0f} kcyc")
