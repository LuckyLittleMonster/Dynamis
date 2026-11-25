"""NVE run from the equilibrated state.  python run_nve.py NAME METHOD DT K PS [--diag]
METHOD: vv | A (UMA molecular graph) | B2 (harmonic bonds+angles) | B4 (quartic polynomial bonds/angles)"""
import sys, time, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
name, method, dt, K, ps = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
diag_on = "--diag" in sys.argv
R = "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study/runs/"
s = System()
u = UMA(s)
eq = torch.load(R + "equil.pt")
x = eq["x"].to(dev); v = eq["v"].to(dev)
bmods = {}
for tag, (bo, ao) in {"B2": (2, 2), "B4": (4, 4)}.items():
    b = Bonded(s, bo, ao)
    b.fit([a.to(dev) for a, _ in eq["snaps"]], [c.to(dev) for _, c in eq["snaps"]])
    bmods[tag] = b
fast = {"vv": None, "A": u.mol, "B2": bmods["B2"], "B4": bmods["B4"]}[method]
diag_store = []
def diag(x, Ffull):
    _, FA = u.mol(x); _, FB2 = bmods["B2"](x); _, FB4 = bmods["B4"](x)
    diag_store.append(torch.stack([Ffull, Ffull - FA, Ffull - FB2, Ffull - FB4]).float())
n_outer = int(round(ps * 1000 / (dt * K)))
print(f"{name}: method {method} dt {dt} K {K} outer {K*dt} fs, {n_outer} outer steps, T0 {s.temp(v):.1f}", flush=True)
rec = respa(s, u.full, fast, x, v, dt, K, n_outer, diag=diag if diag_on else None, log=True)
out = {k: rec[k] for k in ("t", "Epot", "KE", "snap_t", "snap_x", "snap_v", "wall")}
out["unstable"] = rec.get("unstable", False)
out["dch"] = torch.stack(rec["dch"]).cpu(); out["doo"] = torch.stack(rec["doo"]).cpu()
V = torch.stack(rec["vout"])                    # [T, N, 3] at outer steps
nl = min(V.shape[0] // 2, int(round(150 / (dt * K))) + 1)
out["vacf"] = {el: torch.stack([(V[:V.shape[0] - l, s.z == el] * V[l:, s.z == el]).sum(-1).mean() for l in range(nl)]).cpu()
               for el in (1, 6, 8)}
out["vacf_dt"] = dt * K
out["ang"] = s.angles(rec["x"]).cpu()
out.update(method=method, dt=dt, K=K, nfull=u.nfull, nmol=u.nmol, nB=sum(b.n for b in bmods.values()))
if diag_on:
    out["diagF"] = torch.stack(diag_store).cpu()
torch.save(out, R + name + ".pt")
print(f"done {name}: wall {rec['wall']:.1f}s full evals {u.nfull}", flush=True)
