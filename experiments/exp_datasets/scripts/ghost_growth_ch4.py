#!/usr/bin/env python3
"""ghost_growth_ch4.py — offline proxy for the W=2 halo growth of NOTES_INTEG_PAD.md (CPU).

Reads <out>_nve_traj.npz dumps (equilibrate_ch4_uma.py --nve-steps N --dump-every k). The partition is FIXED at
the first frame (as in Dynamis between repartitions): W slabs along x (or a 2-way split along the largest-extent
Morton bit = x for W=2). Per frame and rank: n_ghost = atoms owned by other ranks within (cutoff + skin) of any
atom owned by this rank (periodic). Prints n_ghost per frame and the growth max/first.

    python ghost_growth_ch4.py <a>_nve_traj.npz [<b>_nve_traj.npz ...] [--W 2] [--rc 6.5]
"""
import argparse

import numpy as np
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj", nargs="+")
    ap.add_argument("--W", type=int, default=2)
    ap.add_argument("--rc", type=float, default=6.5, help="cutoff 6.0 + 0.5 ghost buffer")
    args = ap.parse_args()
    for path in args.traj:
        z = np.load(path)
        P, L, every = z["positions"], float(z["L"]), int(z["every"])
        owner = np.minimum((np.mod(P[0][:, 0], L) / (L / args.W)).astype(int), args.W - 1)
        res = []
        for f in P:
            f = np.mod(f.astype(np.float64), L)
            f[f >= L] = 0.0
            row = []
            for r in range(args.W):
                mine, other = np.where(owner == r)[0], np.where(owner != r)[0]
                t = cKDTree(f[mine], boxsize=L)
                d, _ = t.query(f[other], k=1, distance_upper_bound=args.rc)
                row.append(int(np.isfinite(d).sum()))
            res.append(row)
        res = np.array(res)
        print(f"{path.split('/')[-1]}: N={P.shape[1]} L={L:g} W={args.W} rc={args.rc} frames every {every} steps")
        for r in range(args.W):
            g = res[:, r]
            print(f"  rank {r}: n_ghost {g.tolist()}  max/first {g.max() / g[0]:.3f}  last/first {g[-1] / g[0]:.3f}")


if __name__ == "__main__":
    main()
