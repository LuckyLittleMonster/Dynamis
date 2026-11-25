#!/usr/bin/env python3
"""replicate_ch4_eq.py — write equilibrated CH4/O2 boxes (equilibrate_ch4_uma.py npz) as extended xyz,
optionally replicated periodically n x n x n.

Positions: the equilibrated box (wrapped into [0, L)) tiled n^3 times -> box n*L, still in [0, n*L).
Momenta: n = 1 keeps the equilibrated velocities (exactly rescaled to T_K, COM removed);
n > 1 RE-DRAWS Maxwell-Boltzmann momenta at T_K (per-atom masses, COM removed, RandomState(seed))
so the periodic images do not move in lockstep. ASE momenta convention (amu*A/t_ase, p = m v / ase.units.fs),
which Dynamis' TrajectoryReader converts back to A/fs. Atom order: image-major, each image in the original
molecule-major order (C H H H H | O O). Never overwrites an existing file.

    python replicate_ch4_eq.py <work>/ch4_16k.npz --rep 1 2 4 --out-dir <dir> --source-k 16 \
        --note 'quench 400 + Bussi NVT 298 K 3 ps'
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from equilibrate_ch4_uma import molecule_ids  # noqa: E402

SYM = {1: "H", 6: "C", 8: "O"}
MASS = {1: 1.008, 6: 12.011, 8: 15.999}  # == dynamis_integrator.masses (and ASE)
ASE_FS = 0.09822694788464063  # ase.units.fs
KB_EV = 8.617333262e-5
EV_PER_A_TO_AMU_A_PER_FS2 = 0.0096485332


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--rep", type=int, nargs="+", default=[1])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--temperature", type=float, default=298.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--name", default="mixed", help="file name: ch4_<k>k_<name>.xyz")
    ap.add_argument("--note", default="", help="equilibration description for the header")
    ap.add_argument("--source-note", default=" (03_generate_ch4.py --variants random, seed 44, min_dist 2.2)",
                    help="appended to the source file name in the header")
    args = ap.parse_args()

    z = np.load(args.npz)
    pos, vel, typ, L = z["positions"], z["velocities"], z["types"], float(z["L"])
    meta = json.loads(str(z["meta"]))
    N = len(typ)
    m = np.array([MASS[int(t)] for t in typ])
    pos = np.mod(pos, L)
    pos[pos >= L] = 0.0
    # make every molecule whole (minimum image w.r.t. its first atom) BEFORE tiling: otherwise a molecule split by
    # the small box's boundary gets its atoms from two different images in the big box (positions are still a
    # correct periodic tiling, but the molecule-major order no longer groups bonded atoms)
    mol = molecule_ids(typ)
    first = np.r_[0, np.flatnonzero(np.diff(mol)) + 1][mol]
    d = pos - pos[first]
    pos = pos[first] + d - L * np.round(d / L)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for n in args.rep:
        shifts = np.array([(i, j, k) for i in range(n) for j in range(n) for k in range(n)], dtype=np.float64) * L
        P = np.mod((pos[None] + shifts[:, None]).reshape(-1, 3), n * L)  # wrap into [0, n L)
        P[P >= n * L] = 0.0
        T = np.tile(typ, n**3)
        M = np.tile(m, n**3)
        Ln = n * L
        if n == 1:
            V = vel - (M[:, None] * vel).sum(0) / M.sum()
            mom_src = "equilibrated velocities (rescaled to T_K, COM removed)"
        else:
            rng = np.random.RandomState(args.seed + n)
            kT = KB_EV * args.temperature * EV_PER_A_TO_AMU_A_PER_FS2
            V = rng.standard_normal((len(T), 3)) * np.sqrt(kT / M)[:, None]
            V -= (M[:, None] * V).sum(0) / M.sum()
            mom_src = f"Maxwell-Boltzmann re-draw RandomState({args.seed + n})"
        dof = 3 * len(T) - 3
        Tcur = (M[:, None] * V * V).sum() / EV_PER_A_TO_AMU_A_PER_FS2 / (dof * KB_EV)
        V *= np.sqrt(args.temperature / Tcur)
        p = M[:, None] * V / ASE_FS  # ASE momenta
        k = int(round(len(T) / 1000))
        out = args.out_dir / f"ch4_{k}k_{args.name}.xyz"
        if out.exists():
            print(f"SKIP (exists, never overwritten): {out}")
            continue
        src = Path(meta["xyz"]).name
        header = (f'Lattice="{Ln:.6f} 0.0 0.0 0.0 {Ln:.6f} 0.0 0.0 0.0 {Ln:.6f}" '
                  f"Properties=species:S:1:pos:R:3:momenta:R:3 T_K={args.temperature:g} "
                  f'pbc="T T T" source="{src}{args.source_note}" '
                  f'equil="uma-s-1p2 omol fused TF32 Dynamis W=1 Verlet dt {meta["dt"]} fs: quench '
                  f'{meta["quench_steps"]} steps @ {meta["quench_T"]:g} K + {meta.get("thermostat", "bussi").capitalize()} NVT {meta["nvt_steps"]} steps '
                  f'({meta["nvt_steps"] * meta["dt"] / 1000:g} ps) @ {meta["temperature"]:g} K tau(1/gamma) {meta["tau_fs"]:g} fs '
                  f'seed {meta["seed"]}{(" " + args.note) if args.note else ""}" '
                  f'replicate="{n}x{n}x{n} of {N}-atom box L={L:g}" momenta="{mom_src}"')
        sym = np.array([SYM[int(t)] for t in T])
        rec = np.empty(len(T), dtype=[("s", "U2"), ("x", "f8"), ("y", "f8"), ("z", "f8"),
                                      ("px", "f8"), ("py", "f8"), ("pz", "f8")])
        rec["s"] = sym
        rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
        rec["px"], rec["py"], rec["pz"] = p[:, 0], p[:, 1], p[:, 2]
        with open(out, "w", encoding="utf-8") as f:
            f.write(f"{len(T)}\n{header}\n")
            np.savetxt(f, rec, fmt="%-2s%14.8f%14.8f%14.8f%14.8f%14.8f%14.8f")
        print(f"wrote {out}: N={len(T)} L={Ln:g} T={args.temperature} K")


if __name__ == "__main__":
    main()
