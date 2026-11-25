#!/usr/bin/env python3
"""verify_ch4_eq.py — checks for CH4/O2 xyz files (mixed / equilibrated sets).

Per file: positions inside [0, L), min intermolecular distances, intact C-H / O-O bonds, O-O association
counts, species uniformity (per-slab C / O2 counts along x, y, z, per-cell atom counts, local O fraction around
C), and the temperature as Dynamis' TrajectoryReader sees it (velocities A/fs, 3N-3 dof, COM removed).
CPU only.   python verify_ch4_eq.py <dir>/ch4_*k_mixed.xyz
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from equilibrate_ch4_uma import metrics, molecule_ids  # noqa: E402

KB = 8.617333262e-5


def f3(x):
    return ">2.6" if x is None else f"{x:.3f}"

U = 0.0096485332


def main():
    from dynamis_state import ATOMIC_MASSES as TORCH_MASSES
    from dynamis_state import TrajectoryReader

    for path in sys.argv[1:]:
        mi, cell, pbc = TrajectoryReader.read(path)
        L = float(cell[0, 0])
        pos = mi.atom_positions.double().numpy()
        typ = mi.atom_types.reshape(-1).numpy().astype(np.int64)
        v = mi.atom_velocities.double()
        m = TORCH_MASSES[mi.atom_types.reshape(-1).long()].double()
        v = v - (m[:, None] * v).sum(0) / m.sum()
        T = (m[:, None] * v * v).sum().item() / U / ((3 * len(typ) - 3) * KB)
        inside = bool(((pos >= 0) & (pos < L)).all())
        mt = metrics(pos.copy(), typ, molecule_ids(typ), L, v.numpy())
        cnt = mt["cell_atoms_min_max_mean_cv"]
        sl = {a: (np.array(mt[f"slab_{a}_Cfrac"]).min(), np.array(mt[f"slab_{a}_Cfrac"]).max()) for a in "xyz"}
        print(f"{os.path.basename(path)}: N={len(typ)} L={L:g} inside={inside} T={T:.2f} K | min inter "
              f"{f3(mt['min_inter_A'])} A (OO {f3(mt['min_inter_OO'])}, HO {f3(mt['min_inter_HO'])}, HH "
              f"{f3(mt['min_inter_HH'])}) | inter O-O pairs <1.6/2.0/2.5 A {mt['inter_OO_pairs_lt_1p6_2p0_2p5']} "
              f"(of {int((typ == 8).sum() // 2)} O2) | O2 bond {np.round(mt['O2_bond_mean_min_max'], 3).tolist()} "
              f"CH {np.round(mt['CH_bond_mean_min_max'], 3).tolist()} | {mt['cell_A']:.2f} A cells: atoms "
              f"min/max {cnt[0]}/{cnt[1]} mean {cnt[2]:.1f} cv {cnt[3]:.3f} | slab C/(C+O2) min-max "
              + " ".join(f"{a} {lo:.3f}-{hi:.3f}" for a, (lo, hi) in sl.items())
              + f" | O frac around C (6 A) {mt['local_Ofrac_around_C_6A'][0]:.3f} vs global "
              f"{mt['local_Ofrac_around_C_6A'][1]:.3f} | cell C-fraction var / binomial "
              f"{mt['cell_Cfrac_var_ratio']:.2f} | T trans/internal "
              f"{mt['T_total_trans_internal'][1]:.1f}/{mt['T_total_trans_internal'][2]:.1f} K", flush=True)


if __name__ == "__main__":
    main()
