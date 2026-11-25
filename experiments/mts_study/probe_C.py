"""Model C: UMA truncated to L of 4 layers (same energy head) on the full graph: cost and |F_full - F_C|."""
import sys, time, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
s = System(); u = UMA(s)
bb = u.pred.model.module.backbone
NL = bb.num_layers
eq = torch.load("/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study/runs/equil.pt")
xs = [a.to(dev) for a, _ in eq["snaps"][::4]]
def ev(L, x):
    bb.num_layers = L
    return u.full(x)
for L in (NL, 1, 2, 3, NL):
    for _ in range(2): ev(L, xs[0])
    torch.cuda.synchronize(); t = time.time()
    for x in xs: ev(L, x)
    torch.cuda.synchronize(); tl = (time.time() - t) / len(xs) * 1e3
    res = []
    for x in xs:
        _, Ff = ev(NL, x); _, Fc = ev(L, x)
        res.append(((Ff - Fc).pow(2).mean() / Ff.pow(2).mean()).item())
    print(f"L={L}: {tl:.1f} ms/eval (contended GPU), rel. MSE |F_full-F_C|^2/|F_full|^2 = {np.mean(res):.4f}", flush=True)
bb.num_layers = NL
