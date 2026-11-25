import sys, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
dt = float(sys.argv[1]); tt = float(sys.argv[2])
s = System(); u = UMA(s)
x = s.x0.clone(); v = s.maxwell(298.0, 1)
E, F = u.full(x); fn = F.norm(dim=-1); print("max|F|", fn.max().item(), "atom z", s.z[fn.argmax()].item())
rec = respa(s, u.full, None, x, v, dt, 1, int(round(tt / dt)), log=True)
Et = np.array(rec["Epot"]) + np.array(rec["KE"])
print(f"dt {dt}: dEtot/atom meV at end {(Et[-1]-Et[0])/s.N*1e3:.3f}, max |dE| {np.abs(Et-Et[0]).max()/s.N*1e3:.3f}")
