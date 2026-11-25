"""Per-eval cost of full UMA, molecular-graph UMA, bonded model (compiled or eager), with changing positions."""
import sys, time, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
comp = "--compile" in sys.argv
s = System(); u = UMA(s, compile_=comp)
eq = torch.load("/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study/runs/equil.pt")
x = eq["x"].to(dev)
b = Bonded(s, 4, 4); b.p = torch.ones(8, device=dev, dtype=torch.float64) * 0.1
g = torch.Generator(device=dev).manual_seed(0)
xs = [x + 0.01 * torch.randn(x.shape, generator=g, device=dev, dtype=torch.float64) for _ in range(30)]
for nm, f in (("full", u.full), ("mol", u.mol), ("bonded", b)):
    t = time.time()
    for xx in xs[:10]: f(xx)
    torch.cuda.synchronize(); tw = time.time() - t
    t = time.time()
    for xx in xs[10:]: f(xx)
    torch.cuda.synchronize()
    print(f"{'compiled' if comp else 'eager'} {nm}: warmup10 {tw:.1f}s, steady {(time.time() - t) / 20 * 1e3:.2f} ms/eval", flush=True)
# bonded forces: compiled (reduce-overhead / CUDA graphs), no host sync
def bforce(x):
    xg = x.detach().requires_grad_(True)
    phis = b.features(xg)
    E = sum(pi * ph for pi, ph in zip(b.p, phis))
    return torch.autograd.grad(E, xg)[0]
try:
    def bf_analytic_free(x):
        with torch.enable_grad():
            return bforce(x)
    cf = torch.compile(bf_analytic_free)
    for xx in xs[:10]: cf(xx)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(5):
        for xx in xs[10:]: cf(xx)
    torch.cuda.synchronize()
    print(f"bonded compiled (no sync): {(time.time() - t) / 100 * 1e3:.3f} ms/eval", flush=True)
except Exception as e:
    print("bonded compile failed:", repr(e)[:300])
