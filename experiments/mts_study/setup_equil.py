import sys, time, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
nsteps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
s = System()
cnt = torch.bincount(s.mol); assert set(cnt.tolist()) == {5, 2}, cnt.unique()
u = UMA(s)
x = s.x0.clone()
def tm(f, n=20):
    for _ in range(3): f(x)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f(x)
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
E, F = u.full(x); Em, Fm = u.mol(x)
print(f"E_full {E:.4f} eV, E_mol {Em:.4f} eV, |F_full| rms {F.pow(2).mean().sqrt():.3f}, |F_full-F_mol| rms {(F-Fm).pow(2).mean().sqrt():.3f}")
b = Bonded(s, 2, 2); b.p = torch.ones(6, device=dev, dtype=torch.float64)
print(f"cost eager TF32: full {tm(u.full):.2f} ms, mol {tm(u.mol):.2f} ms, bonded {tm(b):.3f} ms")
cont = "--cont" in sys.argv
if cont:
    eq = torch.load("/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study/runs/equil.pt")
    x = eq["x"].to(dev); v = eq["v"].to(dev)
    torch.save(eq, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study/runs/equil_stage1.pt")
else:
    v = s.maxwell(298.0, seed=1)
gam = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else 0.03
x, v, snaps = langevin(s, u.full, x, v, 0.5, gam, 298.0, nsteps, seed=2 + cont, collect_every=10)
snaps = snaps[len(snaps) // 3:]
torch.save(dict(x=x.cpu(), v=v.cpu(), snaps=[(a.cpu(), c.cpu()) for a, c in snaps]),
           "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study/runs/equil.pt")
print("saved equil, T", s.temp(v))
