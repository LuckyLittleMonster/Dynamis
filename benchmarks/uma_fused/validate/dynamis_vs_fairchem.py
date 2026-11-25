"""Dynamis UMAModel (stock, eager TF32, W=1) vs fairchem's own predict with ITS OWN on-the-fly PBC graph
(external_graph_gen=False, AtomicData.from_ase) on the CH4 xyz: energy / forces at t=0, the same with the old
-cell_offsets re-introduced (monkeypatch, no library edit), and a short NVE (velocity Verlet 0.5 fs, same MB
velocities) with fairchem-native forces to compare the temperature trace with Dynamis' (NOTES_VALIDATE.md).
Usage: python dynamis_vs_fairchem.py [system] [nve_steps]"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dynamis_md as D  # noqa: E402

system = sys.argv[1] if len(sys.argv) > 1 else "ch4_2k_splited"
nsteps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
from ase.io import read  # noqa: E402
from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as U  # noqa: E402
from dynamis_state import ATOMIC_MASSES as TORCH_MASSES  # noqa: E402
from fairchem.core import pretrained_mlip  # noqa: E402
from fairchem.core.datasets.atomic_data import AtomicData  # noqa: E402
from fairchem.core.units.mlip_unit import InferenceSettings  # noqa: E402
import dynamis_model.nnp.uma as UM  # noqa: E402

path = os.path.join(D.DATA, system + ".xyz")
atoms = read(path)
L = float(atoms.cell.array[0, 0])
model = D.make_model(False, False)
sim = D.make_sim(model, system, 0.5, os.environ.get("TMPDIR", "/tmp") + "/dvf")
st = sim.state._state
mi = st.local_molecular_info
xd = mi.atom_positions.double()
N = xd.shape[0]
# map Dynamis order -> xyz order by position (minimum image)
xa = torch.tensor(atoms.get_positions(), dtype=torch.float64, device=xd.device)
d = xd[:, None, :] - xa[None, :, :]
d -= torch.round(d / L) * L
dist = d.norm(dim=-1)
idx = dist.argmin(1)
print(f"N={N}, mapping max residual {dist.min(1).values.max().item():.2e} A, unique {idx.unique().numel()}")
assert idx.unique().numel() == N
zd = mi.atom_types.reshape(-1).long()
assert torch.equal(zd.cpu(), torch.tensor(atoms.get_atomic_numbers())[idx.cpu()])

ed, fd = model(st)
ed, fd = ed.double().item() / U, fd.double() / U

# old sign
orig = UM.radius_graph_pbc_cuda
UM.radius_graph_pbc_cuda = lambda *a, **k: (lambda r: (r[0], -r[1], r[2]))(orig(*a, **k))
ew, fw = model(st)
ew, fw = ew.double().item() / U, fw.double() / U
UM.radius_graph_pbc_cuda = orig

settings = InferenceSettings(tf32=True, merge_mole=True, compile=False, activation_checkpointing=False,
                             external_graph_gen=False)
pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings, device="cuda")
atoms.info.update(charge=0, spin=1)


def fc(pos_xyz):
    a = atoms.copy()
    a.set_positions(pos_xyz)
    a.wrap()
    data = AtomicData.from_ase(a, task_name="omol", r_edges=False, r_data_keys=["spin", "charge"])
    data.dataset = ["omol"]
    o = pred.predict(data)   # CPU data: the predict unit moves it (lazy MOLE init needs CPU data first)
    return o["energy"].double().item(), o["forces"].double()


ef, ff = fc(atoms.get_positions())
ff_d = ff[idx]   # xyz order -> Dynamis order
rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
print(f"E fairchem-native {ef:.4f}  Dynamis(+co) {ed:.4f} (diff {ed - ef:+.4f} eV, rel {abs(ed - ef) / abs(ef):.1e})  "
      f"Dynamis(-co, old) {ew:.4f} (diff {ew - ef:+.4f})")
print(f"forces rel vs fairchem-native: Dynamis(+co) {rel(fd, ff_d):.2e} (max abs {(fd - ff_d).abs().max().item():.2e})"
      f"  Dynamis(-co) {rel(fw, ff_d):.2e} (max abs {(fw - ff_d).abs().max().item():.2e} eV/A)")

# short NVE with fairchem-native forces from the same MB velocities as dynamis_md (seed 1234, Dynamis order)
if nsteps > 0:
    m = TORCH_MASSES.to(xd.device)[zd].double()
    v_d = mi.atom_velocities.double()               # A/fs, set by D.make_sim -> set_velocities
    inv = torch.empty_like(idx)
    inv[idx] = torch.arange(N, device=idx.device)   # xyz index -> Dynamis index
    v = v_d[inv].clone()
    mx = m[inv][:, None]
    x = xa.clone()
    dt = 0.5
    kB = 8.617333262e-5
    f = ff.clone()
    Ts = []
    for s in range(nsteps):
        v += 0.5 * dt * f * U / mx
        x += dt * v
        e, f = fc(x.cpu().numpy())
        v += 0.5 * dt * f * U / mx
        if s % 10 == 0 or s == nsteps - 1:
            ek = 0.5 * (mx * v ** 2).sum().item() / U
            Ts.append((s, e, ek, e + ek, 2 * ek / ((3 * N - 3) * kB)))
    Ts = np.array(Ts)
    np.savez(f"logs/val/fcnative_nve_{system}.npz", rows=Ts)
    print("fairchem-native NVE (step, Epot-Epot0, T):")
    for r in Ts:
        print(f"  {int(r[0])} {r[1] - Ts[0, 1]:+.3f} {r[4]:.1f}")
    print(f"Etot drift {Ts[-1, 3] - Ts[0, 3]:+.4f} eV, std {Ts[:, 3].std():.4f}")
if torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()
