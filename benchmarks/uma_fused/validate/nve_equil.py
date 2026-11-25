"""NVE from a 298 K pre-equilibrated state (NOTES_VALIDATE.md): Dynamis Simulator (Verlet 0.5 fs, compiled TF32),
298 K MB start, EQ steps with simple velocity rescaling to 298 K every 10 steps (absorbs the PE release of the
unrelaxed xyz), then STEPS of plain NVE: Etot drift / fluctuation and the temperature trace.
Usage: python nve_equil.py stock|fused|fused-graph [system] [EQ] [STEPS]"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dynamis_md as D  # noqa: E402
from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as U  # noqa: E402

kind = sys.argv[1]
system = sys.argv[2] if len(sys.argv) > 2 else "ch4_2k_splited"
EQ = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
T0, kB, dt = 298.0, 8.617333262e-5, 0.5
os.environ.setdefault("DYNAMIS_UMA_GRAPH_PAD", "1.03")
model = D.make_model(kind != "stock", True, kind == "fused-graph")
sim = D.make_sim(model, system, dt, os.environ.get("TMPDIR", "/tmp") + "/nve_equil")
st = sim.state._state
mi = st.local_molecular_info
N = mi.num_atoms
dof = 3 * N - 3
temp = lambda: 2 * D.kinetic_ev(st).item() / (dof * kB)  # noqa: E731
t0 = time.time()
eq_T = []
for s in range(EQ):
    sim.step(dt)
    if s % 10 == 9:
        T = temp()
        eq_T.append(T)
        mi.atom_velocities.mul_((T0 / T) ** 0.5)
print(f"{kind} {system} N={N}: equilibration {EQ} steps (rescale every 10) {time.time() - t0:.1f} s; T before rescale "
      f"first/last 10: {np.round(eq_T[:10], 0).tolist()} / {np.round(eq_T[-10:], 0).tolist()}", flush=True)
rows, times = [], []
for s in range(STEPS):
    ta = time.perf_counter()
    epot, _ = sim.step(dt)
    if s % 10 == 0 or s == STEPS - 1:
        ep = epot.double().item() / U
        ek = D.kinetic_ev(st).item()
        rows.append((s, ep, ek, ep + ek, 2 * ek / (dof * kB)))
    torch.cuda.synchronize()
    times.append((time.perf_counter() - ta) * 1e3)
r = np.array(rows)
t = np.array(times)
etot, T = r[:, 3], r[:, 4]
fit = np.polyfit(r[:, 0], etot, 1)
resid = etot - np.polyval(fit, r[:, 0])
print(f"== NVE after eq: {STEPS} steps dt {dt} fs: Etot drift end-start {etot[-1] - etot[0]:+.4f} eV, slope "
      f"{fit[0] * 1000:+.4f} eV/1000 steps, std {etot.std():.4f} (detrended {resid.std():.4f}), max-min "
      f"{etot.max() - etot.min():.4f} eV  |Etot| {abs(etot[0]):.0f}")
print(f"T: mean {T.mean():.1f} K, std {T.std():.1f}, first 200 steps mean {T[:20].mean():.1f}, last 200 steps mean "
      f"{T[-20:].mean():.1f}, min {T.min():.1f} max {T.max():.1f}; Epot slope {np.polyfit(r[:, 0], r[:, 1], 1)[0] * 1000:+.3f} eV/1000 steps")
print("T every 100 steps:", np.round(T[::10], 1).tolist())
print(f"step ms median {np.median(t[20:]):.2f} p99 {np.percentile(t[20:], 99):.2f}")
np.savez(f"logs/val/nve_eq_{kind}_{system}.npz", rows=r, times=t, eq_T=np.array(eq_T))
if torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()
