#!/usr/bin/env python3
"""equilibrate_ch4_uma.py — relax + thermalise a CH4/O2 system with UMA-s through Dynamis.

Single GPU (W = 1) Dynamis Simulator, velocity Verlet dt 0.5 fs, UMAModel("uma-s-1p2", omol)
with fused=True, fused_graph=True, TF32, torch.compile (the integration path of NOTES_INTEG_A.md /
benchmarks/uma_fused/dynamis_md.py). Protocol:

  1. quench   (--quench-steps, default 400 = 200 fs): strongly damped dynamics from v = 0:
              after every step the per-atom speed is clipped to the 3-sigma Maxwell speed at
              --quench-T (default 50 K) and the total kinetic temperature is rescaled down to
              --quench-T -> removes the strain / close contacts of the unrelaxed random placement.
  2. heat+NVT (--nvt-steps): Bussi-Donadio-Parrinello stochastic velocity rescaling (canonical) to
              --temperature (298 K), tau --tau-fs (100 fs), applied every step; starts by rescaling
              the quenched velocities to the target.
Every --log-every steps: T, Epot; every --metric-every steps: mixing / density metrics and O-O
pair statistics (see metrics()), written as a checkpoint npz (positions wrapped into [0, L), velocities
in A/fs, both in the ORIGINAL atom order (partition_indices = global ids)). The final npz is what
replicate_ch4_eq.py turns into .xyz files.

    python equilibrate_ch4_uma.py --xyz <raw>/ch4_2k_random.xyz --out <work>/ch4_2k --nvt-steps 6000
"""
import argparse
import json
import os
import socket
import time

import numpy as np
import torch

KB = 8.617333262e-5  # eV/K
SYM = {1: "H", 6: "C", 8: "O"}


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def molecule_ids(types):
    """molecule id per atom for the generator's molecule-major order (C H H H H | O O)."""
    mol = np.empty(len(types), dtype=np.int64)
    i = m = 0
    while i < len(types):
        k = 5 if types[i] == 6 else 2
        assert types[i] in (6, 8) and (k == 2 and types[i + 1] == 8 or k == 5 and (types[i + 1 : i + 5] == 1).all())
        mol[i : i + k] = m
        i += k
        m += 1
    return mol


def kinetic_split(vel, types, mol):
    """(T_total, T_trans = molecular centre-of-mass translation, T_internal = rotation + vibration), K."""
    U, kB = 0.0096485332, 8.617333262e-5
    m = np.array([{1: 1.008, 6: 12.011, 8: 15.999}[int(t)] for t in types])
    Mm = np.bincount(mol, weights=m)
    P = np.stack([np.bincount(mol, weights=m * vel[:, k]) for k in range(3)], 1)
    Ktr = 0.5 * (P**2 / Mm[:, None]).sum() / U
    Kt = 0.5 * (m[:, None] * vel * vel).sum() / U
    nm, n = len(Mm), len(types)
    return 2 * Kt / ((3 * n - 3) * kB), 2 * Ktr / ((3 * nm - 3) * kB), 2 * (Kt - Ktr) / ((3 * n - 3 * nm) * kB)


def metrics(pos, types, mol, L, vel=None):
    """Mixing / density uniformity + O-O association statistics (numpy/scipy, CPU)."""
    from scipy.spatial import cKDTree

    pos = np.mod(pos, L)
    pos[pos >= L] = 0.0
    out = {}
    if vel is not None:
        out["T_total_trans_internal"] = [float(x) for x in kinetic_split(vel, types, mol)]
    nslab = max(2, int(round(L / 9.5)))  # ~9.5 A slabs / cells (the user's 2k cell size)
    isC, isO = types == 6, types == 8
    for ax, name in enumerate("xyz"):
        b = np.minimum((pos[:, ax] / (L / nslab)).astype(int), nslab - 1)
        c = np.bincount(b[isC], minlength=nslab)
        o = np.bincount(b[isO], minlength=nslab) / 2
        out[f"slab_{name}_C"] = c.tolist()
        out[f"slab_{name}_O2"] = o.tolist()
        out[f"slab_{name}_Cfrac"] = np.round(c / (c + o), 3).tolist()
    cell = np.minimum((pos / (L / nslab)).astype(int), nslab - 1)
    cid = (cell[:, 0] * nslab + cell[:, 1]) * nslab + cell[:, 2]
    cnt = np.bincount(cid, minlength=nslab**3)
    out["cell_A"] = L / nslab
    out["cell_atoms_min_max_mean_cv"] = [int(cnt.min()), int(cnt.max()), float(cnt.mean()), float(cnt.std() / cnt.mean())]
    # composition fluctuation per cell vs ideal random mixing (binomial given the cell's molecule count):
    # ratio 1 = random mixing, > 1 = demixing / clustering of like molecules (computed on molecule counts)
    nC = np.bincount(cid[isC], minlength=nslab**3).astype(float)
    nO2 = np.bincount(cid[isO], minlength=nslab**3) / 2.0
    nm = nC + nO2
    ok = nm > 0
    p = nC.sum() / nm.sum()
    out["cell_Cfrac_var_ratio"] = float(((nC[ok] - p * nm[ok]) ** 2).sum() / (p * (1 - p) * nm[ok]).sum())
    tree = cKDTree(pos, boxsize=L)
    heavy = np.where(isC | isO)[0]
    th = cKDTree(pos[heavy], boxsize=L)
    nb = th.query_ball_point(pos[isC], r=6.0)
    # excluding the central C itself (each C is in its own neighbour list)
    fO = [np.sum(types[heavy[np.array(n)]] == 8) / (len(n) - 1) if len(n) > 1 else np.nan for n in nb]
    gfO = isO.sum() / (isO.sum() + isC.sum())
    out["local_Ofrac_around_C_6A"] = [float(np.nanmean(fO)), float(gfO)]  # mixed: ~ global value
    # intermolecular nearest-neighbour distances
    pairs = tree.query_pairs(r=2.6, output_type="ndarray")
    inter = pairs[mol[pairs[:, 0]] != mol[pairs[:, 1]]]
    d = pos[inter[:, 0]] - pos[inter[:, 1]]
    d -= L * np.round(d / L)
    r = np.sqrt((d * d).sum(1))
    ti, tj = types[inter[:, 0]], types[inter[:, 1]]
    out["min_inter_A"] = float(r.min()) if len(r) else None
    for lab, (a, b_) in {"OO": (8, 8), "HO": (1, 8), "HH": (1, 1), "CO": (6, 8)}.items():
        m = ((ti == a) & (tj == b_)) | ((ti == b_) & (tj == a))
        out[f"min_inter_{lab}"] = float(r[m].min()) if m.any() else None
    oo = ((ti == 8) & (tj == 8))
    out["inter_OO_pairs_lt_1p6_2p0_2p5"] = [int((r[oo] < x).sum()) for x in (1.6, 2.0, 2.5)]
    out["inter_HO_pairs_lt_1p2"] = int((r[((ti == 1) & (tj == 8)) | ((ti == 8) & (tj == 1))] < 1.2).sum())
    # intramolecular bonds (dissociation check)
    o_idx = np.where(isO)[0]
    first = o_idx[np.r_[True, mol[o_idx[1:]] != mol[o_idx[:-1]]]]
    dd = pos[first] - pos[first + 1]
    dd -= L * np.round(dd / L)
    rb = np.sqrt((dd * dd).sum(1))
    out["O2_bond_mean_min_max"] = [float(rb.mean()), float(rb.min()), float(rb.max())]
    c_idx = np.where(isC)[0]
    ch = pos[c_idx[:, None] + np.arange(1, 5)[None]] - pos[c_idx][:, None]
    ch -= L * np.round(ch / L)
    rch = np.sqrt((ch * ch).sum(-1))
    out["CH_bond_mean_min_max"] = [float(rch.mean()), float(rch.min()), float(rch.max())]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xyz", required=True)
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.npz, <out>_metrics.jsonl)")
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--quench-steps", type=int, default=400)
    ap.add_argument("--quench-T", type=float, default=50.0)
    ap.add_argument("--nvt-steps", type=int, default=6000)
    ap.add_argument("--nve-steps", type=int, default=0, help="plain NVE check after NVT (0: none)")
    ap.add_argument("--dump-every", type=int, default=0, help="NVE phase: save wrapped positions every N steps "
                    "(<out>_nve_traj.npz, original atom order) for offline ghost-count analysis")
    ap.add_argument("--temperature", type=float, default=298.0)
    ap.add_argument("--tau-fs", type=float, default=100.0, help="Bussi time constant / Langevin 1/gamma (fs)")
    ap.add_argument("--thermostat", choices=("bussi", "langevin"), default="langevin",
                    help="langevin (default since 04:15 UTC): per-atom OU velocity update after every Verlet step "
                         "(thermalises every mode). bussi: global stochastic rescaling -- leaves intramolecular "
                         "modes cold (~200 K) and molecular translation hot (~450-490 K) for ps after the quench")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--metric-every", type=int, default=500)
    ap.add_argument("--no-fused", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--spin", type=int, default=None,
                    help="system spin multiplicity passed to UMAModel (default: UMAModel's default, 1). "
                         "Side test only. NOTE: UMA's spin embedding is a 101-row lookup (multiplicity <= 100): the "
                         "physical 2*n_O2+1 (889 at 2k) device-asserts; anything > a few is out of omol's range")
    args = ap.parse_args()

    os.environ.setdefault("DYNAMIS_UMA_GRAPH_PAD", "1.03")
    from ase.io import read
    from fairchem.core.units.mlip_unit import InferenceSettings
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_state import ATOMIC_MASSES as TORCH_MASSES
    from dynamis_model.nnp import UMAModel
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as U
    from dynamis_state import TorchDistEnv

    L = float(read(args.xyz).cell.array[0, 0])
    settings = InferenceSettings(tf32=True, merge_mole=True, compile=not args.no_compile, activation_checkpointing=False,
                                 external_graph_gen=True)
    model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings,
                     fused=not args.no_fused, fused_graph=not args.no_fused)
    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1, init_method=f"tcp://127.0.0.1:{free_port()}")
    cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=args.dt, total_steps=0, side_length_angstrom=L, cutoff_angstrom=6.0,
                          rebalance_interval=0, traj_interval=0, log_interval=0,
                          output_dir=os.environ.get("TMPDIR", "/tmp") + "/eq_ch4", enable_drift_watchdog=False)
    if args.spin is not None:
        class _SpinModel:  # forwards everything, passes a fixed system spin to __call__
            def __init__(self, inner, spin):
                self._inner, self._spin = inner, torch.tensor([spin], dtype=torch.long, device="cuda")

            def __call__(self, st, *a, **k):
                k.setdefault("spin", self._spin)
                return self._inner(st, *a, **k)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        model = _SpinModel(model, args.spin)
    sim = Simulator(model, Verlet(dt=args.dt), tde.dist_env, cfg, tde.device)
    sim.setup(args.xyz)
    st = sim.state._state
    mi = st.local_molecular_info
    N = mi.num_atoms
    m = TORCH_MASSES.to(mi.atom_positions.device)[mi.atom_types.reshape(-1).long()].double()
    mtot = m.sum()
    dof = 3 * N - 3
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def ekin():  # eV, COM-removed velocities assumed
        return (0.5 * (m[:, None] * mi.atom_velocities.double() ** 2).sum() / U).item()

    def remove_com():
        v = mi.atom_velocities
        v.sub_(((m[:, None] * v.double()).sum(0) / mtot).to(v.dtype))

    def snapshot():
        order = torch.argsort(sim.state.local_partition_info.partition_indices.reshape(-1)).cpu()  # global ids
        pos = mi.atom_positions.double().cpu()[order].numpy()
        vel = mi.atom_velocities.double().cpu()[order].numpy()
        typ = mi.atom_types.reshape(-1).cpu()[order].numpy().astype(np.int64)
        return np.mod(pos, L), vel, typ

    pos0, _, typ0 = snapshot()
    mol = molecule_ids(typ0)
    log = open(args.out + "_metrics.jsonl", "w")

    def record(step, phase, extra):
        pos, vel, typ = snapshot()
        mt = metrics(pos, typ, mol, L, vel)
        mt.update(step=step, phase=phase, **extra)
        log.write(json.dumps(mt) + "\n")
        log.flush()
        np.savez(args.out + ".npz", positions=pos, velocities=vel, types=typ, L=L, step=step, phase=phase,
                 trace=np.array(trace), meta=json.dumps(vars(args)))
        print(f"  [{phase} {step}] min_inter {mt['min_inter_A']:.2f} A (OO {mt['min_inter_OO']}, HO "
              f"{mt['min_inter_HO']}), OO<1.6/2.0/2.5 {mt['inter_OO_pairs_lt_1p6_2p0_2p5']}, O2 bond "
              f"{np.round(mt['O2_bond_mean_min_max'], 3).tolist()}, CH {np.round(mt['CH_bond_mean_min_max'], 3).tolist()}, "
              f"cell atoms min/max/cv {mt['cell_atoms_min_max_mean_cv'][0]}/{mt['cell_atoms_min_max_mean_cv'][1]}/"
              f"{mt['cell_atoms_min_max_mean_cv'][3]:.3f}, Ofrac@C {mt['local_Ofrac_around_C_6A'][0]:.3f} "
              f"(global {mt['local_Ofrac_around_C_6A'][1]:.3f}), T tot/trans/int "
              f"{np.round(mt['T_total_trans_internal'], 1).tolist()}, slab_x_Cfrac {mt['slab_x_Cfrac']}", flush=True)

    trace = []  # (step, phase 0/1, T before thermostat, Epot eV)
    print(f"{args.xyz}: N={N} L={L} dof={dof}; quench {args.quench_steps} @ {args.quench_T} K, NVT "
          f"{args.nvt_steps} @ {args.temperature} K tau {args.tau_fs} fs, dt {args.dt}", flush=True)
    record(0, "start", {})
    # ---- 1. quench ---------------------------------------------------------------------------------
    if args.quench_steps > 0:
        mi.atom_velocities.zero_()
    kTq = KB * args.quench_T * U  # amu A^2/fs^2
    vmax = (3.0 * (kTq / m)).sqrt()  # 3 sigma per component -> cap on |v| (per atom)
    t0 = time.time()
    for s in range(args.quench_steps):
        epot, f = sim.step(args.dt)
        if s == 0:
            fmax = (f.double().norm(dim=-1).max() / U).item() if torch.is_tensor(f) else float("nan")
            print(f"  first step: Epot {epot.double().item() / U:.3f} eV, max |F| {fmax:.2f} eV/A", flush=True)
        v = mi.atom_velocities
        sp = v.double().norm(dim=-1)
        v.mul_(torch.clamp(vmax / sp.clamp_min(1e-12), max=1.0)[:, None].to(v.dtype))
        remove_com()
        T = 2 * ekin() / (dof * KB)
        if T > args.quench_T:
            v.mul_((args.quench_T / T) ** 0.5)
        if s % args.log_every == 0 or s == args.quench_steps - 1:
            trace.append((s, 0, T, epot.double().item() / U))
            if s % (args.log_every * 10) == 0:
                print(f"  quench {s}: T {T:.1f} K Epot {trace[-1][3]:.3f} eV ({time.time() - t0:.0f} s)", flush=True)
    if args.quench_steps > 0:
        record(args.quench_steps, "quench", {"wall_s": time.time() - t0})
    # ---- 2. NVT (Bussi) ----------------------------------------------------------------------------
    T = 2 * ekin() / (dof * KB)
    if T < 1e-3:  # degenerate: draw MB
        mi.atom_velocities.copy_((torch.randn(N, 3, generator=gen, dtype=torch.float64).to(m.device)
                                  * (KB * args.temperature * U / m[:, None]).sqrt()).to(mi.atom_velocities.dtype))
        remove_com()
        T = 2 * ekin() / (dof * KB)
    if args.nvt_steps > 0:
        mi.atom_velocities.mul_((args.temperature / T) ** 0.5)
    c = float(np.exp(-args.dt / args.tau_fs))
    K0 = 0.5 * dof * KB * args.temperature
    sig = (KB * args.temperature * U / m)[:, None].sqrt()  # MB std per atom, A/fs
    gen_dev = torch.Generator(device=m.device).manual_seed(args.seed)
    t0 = time.time()
    s0 = args.quench_steps
    for s in range(args.nvt_steps):
        epot, _ = sim.step(args.dt)
        K = ekin()
        T = 2 * K / (dof * KB)
        if args.thermostat == "bussi":
            r1 = torch.randn(1, generator=gen, dtype=torch.float64).item()
            sr2 = 2.0 * torch._standard_gamma(torch.tensor([(dof - 1) / 2.0], dtype=torch.float64), generator=gen).item()
            a2 = c + (1 - c) * (sr2 + r1 * r1) * K0 / (dof * K) + 2 * r1 * np.sqrt(c * (1 - c) * K0 / (dof * K))
            mi.atom_velocities.mul_(float(np.sqrt(a2)))
        else:  # Langevin O-step (exact OU over dt) per atom and component, then COM momentum removed
            xi = torch.randn(N, 3, generator=gen_dev, device=m.device, dtype=torch.float64)
            v = mi.atom_velocities
            v.copy_((c * v.double() + np.sqrt(1 - c * c) * sig * xi).to(v.dtype))
            remove_com()
        if s % args.log_every == 0 or s == args.nvt_steps - 1:
            trace.append((s0 + s, 1, T, epot.double().item() / U))
            if s % (args.log_every * 25) == 0:
                done = s + 1
                print(f"  nvt {s}: T {T:.1f} K Epot {trace[-1][3]:.3f} eV ({time.time() - t0:.0f} s, "
                      f"{(time.time() - t0) / done * 1e3:.1f} ms/step)", flush=True)
        if (s + 1) % args.metric_every == 0 or s == args.nvt_steps - 1:
            remove_com()
            tr = np.array([t for t in trace if t[1] == 1])
            last = tr[tr[:, 0] > tr[-1, 0] - 2000]  # last 1 ps
            record(s0 + s + 1, "nvt", {"T_mean_last1ps": float(last[:, 2].mean()),
                                       "Epot_mean_last1ps": float(last[:, 3].mean()),
                                       "Epot_slope_eV_per_ps_last1ps": float(np.polyfit(last[:, 0] * args.dt / 1000,
                                                                                         last[:, 3], 1)[0])
                                       if len(last) > 2 else 0.0, "wall_s": time.time() - t0})
    print(f"done: NVT {args.nvt_steps} steps in {time.time() - t0:.0f} s", flush=True)
    # ---- 3. optional plain NVE check (keeps the current / file velocities) --------------------------
    if args.nve_steps > 0:
        rows, dumps = [], []
        remove_com()
        if args.dump_every:
            dumps.append(snapshot()[0].astype(np.float32))
        for s in range(args.nve_steps):
            epot, _ = sim.step(args.dt)
            if args.dump_every and (s + 1) % args.dump_every == 0:
                dumps.append(snapshot()[0].astype(np.float32))
            if s % 10 == 0 or s == args.nve_steps - 1:
                ep = epot.double().item() / U
                ek = ekin()
                rows.append((s, ep, ek, ep + ek, 2 * ek / (dof * KB)))
        r = np.array(rows)
        et, T = r[:, 3], r[:, 4]
        fit = np.polyfit(r[:, 0], et, 1)
        print(f"== NVE {args.nve_steps} steps dt {args.dt}: Etot drift end-start {et[-1] - et[0]:+.4f} eV, slope "
              f"{fit[0] * 1000:+.4f} eV/1000 steps, std {et.std():.4f}; T start {T[0]:.1f} mean {T.mean():.1f} std "
              f"{T.std():.1f} min {T.min():.1f} max {T.max():.1f}, first/last 100 fs {T[:20].mean():.1f}/"
              f"{T[-20:].mean():.1f} K; Epot slope {np.polyfit(r[:, 0], r[:, 1], 1)[0] * 1000:+.3f} eV/1000 steps",
              flush=True)
        print("T every 50 steps:", np.round(T[::5], 1).tolist(), flush=True)
        np.savez(args.out + "_nve.npz", rows=r)
        if dumps:
            np.savez(args.out + "_nve_traj.npz", positions=np.stack(dumps), types=typ0, L=L, every=args.dump_every)
        record(args.quench_steps + args.nvt_steps + args.nve_steps, "nve", {})
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
