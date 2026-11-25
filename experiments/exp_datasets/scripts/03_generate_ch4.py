#!/usr/bin/env python3
"""03_generate_ch4.py — Version-independent CH4/O2 baseline generator.

Generates the CH4:O2 = 1:2 mixture systems used as scaling baselines, at every
size in the reference table. This replaces the old RDKit-based generator and is
**self-contained** (no rdkit, no dependency on ../../../baseline/generate_xyz.py).

------------------------------------------------------------------------------
Why this rewrite exists — reproducibility across machines / library versions
------------------------------------------------------------------------------
The previous generator built each molecule with RDKit's ETKDG distance-geometry
embedding + UFF force-field optimization, then rotated it with libm sin/cos.
None of that is reproducible: ETKDG/UFF change between RDKit releases, and libm
transcendental functions differ in the last bit between platforms. So "same
seed" did NOT give the same data on a different machine or a different RDKit.

For CH4 (a rigid tetrahedron) and O2 (a rigid dimer) the conformer search was
pure overkill. This version hardcodes the geometry and draws only the things
that are provably stable, giving a clean two-tier guarantee:

  POSITIONS  — bit-identical on **any platform and any NumPy version**.
               They use only:
                 * IEEE-754 correctly-rounded ops (+ - * / sqrt) for geometry,
                 * integer-only RNG (RandomState.permutation / randint) for the
                   grid shuffle and orientation choice,
                 * exact signed-permutation rotation matrices (entries -1/0/1),
                   i.e. NO sin/cos/exp/log anywhere on the position path.

  MOMENTA    — Maxwell-Boltzmann at T_K (the header value, default 298 K) with
               per-atom masses (ASE `MaxwellBoltzmannDistribution` /
               `thermalize_momenta` + `Stationary`), in ASE units amu*A/t_ase.
               Identical across **NumPy versions** (the Gaussians come from the
               legacy RandomState stream, frozen by NEP-19) and across platforms
               up to the last ULP (the Gaussian polar method calls libm `log`,
               which is not correctly rounded). Positions are drawn from a
               SEPARATE RNG stream, so this last-bit momenta variance can never
               perturb the (bit-exact) positions.
               (Before 2026-11-25 the momenta were N(0, 0.5) for every atom,
               independent of mass: ~1379 K, not the 298 K the header claimed.
               `fix_ch4_momenta.py` rewrites old files' momenta in place of
               regenerating them.)

Net effect: you can delete the committed .xyz files and regenerate byte-for-byte
identical positions anywhere. See scripts/README.md for the full policy.

------------------------------------------------------------------------------
Variants
------------------------------------------------------------------------------
  splited  (default)  — normal-density baseline: CH4 at x>0, O2 at x<0, both at
                        physical spacing (min interatomic distance ~1.09 Å).
                        This is the ONLY variant generated / checksummed by
                        default and the one the datasets ship.
  cluster  (opt-in)   — an *intentional extreme* for partition-imbalance stress:
                        CH4 is concentrated into a small corner, which packs
                        atoms far past contact (they OVERLAP by design). It is
                        NOT a normal-density system, is not part of the pinned
                        dataset, and must not be fed to an energy model. Enable
                        explicitly with `--variants cluster`.
  mixed    (opt-in)   — both species uniform across the box, interleaved on a
                        shuffled lattice with the 24 exact cube rotations.
  random   (opt-in)   — "mixed placement": molecules at uniformly random centres
                        in [0, L)^3 with uniformly random orientations (random
                        unit quaternions), CH4/O2 interleaved in random order,
                        rejected (random sequential addition, periodic minimum
                        image) when any atom lies closer than --min-dist (default
                        2.2 Å) to an atom of another molecule. Uniform density and
                        composition, no overlaps; NOT relaxed (equilibrate with
                        equilibrate_ch4_uma.py). Seeded/deterministic for a given
                        NumPy (legacy RandomState stream), but rotations use
                        sqrt/division of Gaussians (libm log in the Gaussian
                        sampler), so bit-exactness across platforms is NOT
                        guaranteed as it is for splited.

Usage
------------------------------------------------------------------------------
    # regenerate the normal-density baselines (splited) into ../baselines/
    python 03_generate_ch4.py

    # a subset of sizes
    python 03_generate_ch4.py --sizes 1 2 4 8

    # opt in to the extreme imbalance-stress variant (see "Variants" above)
    python 03_generate_ch4.py --variants cluster

    # random mixed placement (uniform density, random orientations, no overlaps)
    python 03_generate_ch4.py --variants random --sizes 2 16 --out-dir <new dir>

    # a single custom system
    python 03_generate_ch4.py --single --num-c 111 --box 30 --variant splited \
        --out /tmp/ch4_1k.xyz
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

# ── output schema (unchanged from the original, drop-in compatible) ──────────
TEMPERATURE = 298.0  # default T_K: Maxwell-Boltzmann momenta + header value
PBC = "T T T"
ATOM_FMT = "%-2s%14.8f%14.8f%14.8f%14.8f%14.8f%14.8f"
MOMENTA_STREAM_OFFSET = 1_000_003  # momenta RNG = RandomState(seed + this)

# ── reference size table (identical to the original 03 wrapper) ──────────────
# 1 CH4 = 5 atoms (C + 4H); per CH4 there are 2 O2 = 4 atoms -> 9 atoms / unit.
#   num_ch4  = round(k * 1000 / 9)
#   box_side = round(60 * (k/8)^(1/3))   [Å, constant density scaling]
SIZES_K = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
# Default deliverable: normal-density "splited" only.
DEFAULT_VARIANTS = ["splited"]
# `cluster` is opt-in (see the "Variants" note in the module docstring): CH4 is
# packed into CLUSTER_FRACTION of the box, which overlaps atoms by design — an
# extreme partition-imbalance artifact, not a normal-density system.
CLUSTER_FRACTION = 0.3  # CH4 concentrated in 30% of box linear extent
SEED_SPLITED = 42
SEED_CLUSTER = 43
SEED_RANDOM = 44
MIN_DIST_RANDOM = 2.2  # Å, min atom-atom distance between different molecules ('random')
MAX_TRIALS_RANDOM = 100_000  # per molecule, before giving up (box too dense for min_dist)


def default_seed(variant: str) -> int:
    """'splited' 42, 'random' 44, everything else ('cluster', 'mixed') 43 (as before)."""
    return {"splited": SEED_SPLITED, "random": SEED_RANDOM}.get(variant, SEED_CLUSTER)


def _size_params(target_k: int) -> Tuple[int, int, int]:
    """(num_ch4, box_side_A, total_atoms) for a target size in thousands."""
    num_ch4 = round(target_k * 1000 / 9)
    box_side = round(60.0 * (target_k / 8) ** (1 / 3))
    total_atoms = num_ch4 * 5 + num_ch4 * 2 * 2
    return num_ch4, box_side, total_atoms


# ── hardcoded rigid geometry (centred at the molecular centroid) ─────────────
def ch4_geometry() -> Tuple[List[str], np.ndarray]:
    """CH4: C at origin, 4 H on tetrahedron vertices, C-H = 1.09 Å."""
    bond = 1.09
    s = bond / math.sqrt(3.0)  # correctly-rounded sqrt -> exact
    h = (
        np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
        * s
    )
    coords = np.vstack([np.zeros((1, 3)), h])  # centroid already at origin
    return ["C", "H", "H", "H", "H"], coords


def o2_geometry() -> Tuple[List[str], np.ndarray]:
    """O2: two O along x, bond = 1.21 Å, centred."""
    half = 1.21 / 2.0
    coords = np.array([[half, 0.0, 0.0], [-half, 0.0, 0.0]], dtype=np.float64)
    return ["O", "O"], coords


def max_radius(coords: np.ndarray) -> float:
    return float(np.sqrt((coords**2).sum(axis=1)).max())


# ── the 24 proper rotations of the cube (exact integer matrices) ─────────────
# Every entry is in {-1, 0, 1}; applying one to coordinates is a pure
# axis-permutation-with-signs, so it introduces NO floating-point error and NO
# transcendental calls -> positions stay bit-identical across platforms.
def _cube_rotations() -> np.ndarray:
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3), dtype=np.float64)
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                m[row, col] = sgn
            if round(np.linalg.det(m)) == 1:  # proper rotations only
                mats.append(m)
    return np.array(mats)  # (24, 3, 3)


ROTATIONS_24 = _cube_rotations()


def _place_molecules(
    rotations: np.ndarray, local: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Rotate `local` (A,3) by per-molecule `rotations` (M,3,3) and translate to
    `centers` (M,3). Returns (M*A, 3) in molecule-major order."""
    rotated = np.einsum("mij,aj->mai", rotations, local)  # (M, A, 3)
    atoms = rotated + centers[:, None, :]  # (M, A, 3)
    return atoms.reshape(-1, 3)


# ── deterministic grid center generators (ported from the reference) ─────────
def _grid_counts(
    lengths: Tuple[float, float, float], n: int, largest_spacing: bool
) -> Tuple[int, int, int]:
    """Integer grid counts (nx,ny,nz) with capacity >= n. Pure integer/float
    comparisons -> platform independent."""
    lx, ly, lz = lengths
    total = lx + ly + lz
    k = math.ceil(n ** (1.0 / 3.0))
    nx = max(1, math.ceil(k * (lx / total) * 3))
    ny = max(1, math.ceil(k * (ly / total) * 3))
    nz = max(1, math.ceil(k * (lz / total) * 3))
    while nx * ny * nz < n:
        if largest_spacing:
            sx, sy, sz = lx / nx, ly / ny, lz / nz
            if sx >= sy and sx >= sz:
                nx += 1
            elif sy >= sx and sy >= sz:
                ny += 1
            else:
                nz += 1
        else:
            if lx / nx <= ly / ny and lx / nx <= lz / nz:
                nx += 1
            elif ly / ny <= lx / nx and ly / ny <= lz / nz:
                ny += 1
            else:
                nz += 1
    return nx, ny, nz


def _enumerate_centers(
    bounds: Tuple[float, float, float, float, float, float],
    counts: Tuple[int, int, int],
) -> np.ndarray:
    """All cell centres inside the given [x0,x1]x[y0,y1]x[z0,z1] box, x-major."""
    x0, x1, y0, y1, z0, z1 = bounds
    nx, ny, nz = counts
    lx, ly, lz = max(x1 - x0, 0.0), max(y1 - y0, 0.0), max(z1 - z0, 0.0)
    xs = x0 + (np.arange(nx) + 0.5) * (lx / nx)
    ys = y0 + (np.arange(ny) + 0.5) * (ly / ny)
    zs = z0 + (np.arange(nz) + 0.5) * (lz / nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)


def grid_full_box(
    n: int, a: float, b: float, c: float, margin: float, rng: np.random.RandomState
) -> np.ndarray:
    """n shuffled cell centres in [0,a]x[0,b]x[0,c] (margin from the walls)."""
    counts = _grid_counts((a, b, c), n, largest_spacing=False)
    centers = _enumerate_centers(
        (margin, a - margin, margin, b - margin, margin, c - margin), counts
    )
    perm = rng.permutation(len(centers))
    return centers[perm][:n]


def grid_in_range(
    n: int,
    bounds: Tuple[float, float, float, float, float, float],
    rng: np.random.RandomState,
) -> np.ndarray:
    """n shuffled cell centres inside an explicit bounding box."""
    x0, x1, y0, y1, z0, z1 = bounds
    lengths = (max(x1 - x0, 1e-9), max(y1 - y0, 1e-9), max(z1 - z0, 1e-9))
    counts = _grid_counts(lengths, n, largest_spacing=True)
    centers = _enumerate_centers(bounds, counts)
    perm = rng.permutation(len(centers))
    return centers[perm][:n]


def _random_rotations(m: int, rng: np.random.RandomState) -> np.ndarray:
    """(m,3,3) uniformly distributed proper rotations from random unit quaternions."""
    q = rng.standard_normal((m, 4))
    q /= np.sqrt((q**2).sum(axis=1, keepdims=True))
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def random_placement(
    is_ch4: np.ndarray,
    box: Tuple[float, float, float],
    min_dist: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random sequential addition of rigid CH4 / O2 molecules (order given by
    `is_ch4`) into the periodic box [0,a)x[0,b)x[0,c): uniform random centre +
    uniform random orientation per trial; a trial is rejected if any of its atoms
    is closer than `min_dist` (minimum image) to an already placed atom. Returns
    (species (N,), positions (N,3) wrapped into [0, L)), molecule-major in the
    order of `is_ch4`. Uses a cell list (cell >= min_dist) -> O(1) per trial."""
    ch4_sym, ch4_local = ch4_geometry()
    o2_sym, o2_local = o2_geometry()
    L = np.asarray(box, dtype=np.float64)
    nc = np.maximum((L // min_dist).astype(int), 3)
    csize = L / nc
    n_atoms = int(is_ch4.sum()) * 5 + int((~is_ch4).sum()) * 2
    # generous per-cell capacity: max atoms that fit in a cell with min_dist spacing
    cap = int(np.ceil(np.prod(csize) / (min_dist**3 * 0.5))) + 8
    cells = np.full((nc[0], nc[1], nc[2], cap), -1, dtype=np.int64)
    fill = np.zeros((nc[0], nc[1], nc[2]), dtype=np.int64)
    pos = np.zeros((n_atoms + 1, 3), dtype=np.float64)
    pos[n_atoms] = np.nan  # sentinel row for empty slots (-1 index) -> NaN dist -> ignored
    offs = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int64)  # (27,3)
    md2 = min_dist * min_dist
    species: List[str] = []
    n = 0
    trials_total = 0
    for flag in is_ch4:
        local, sym = (ch4_local, ch4_sym) if flag else (o2_local, o2_sym)
        for t in range(MAX_TRIALS_RANDOM):
            centre = rng.uniform(0.0, 1.0, 3) * L
            R = _random_rotations(1, rng)[0]
            cand = np.mod(local @ R.T + centre, L)  # (k,3)
            ci = np.minimum((cand // csize).astype(np.int64), nc - 1)  # (k,3)
            nb = np.mod(ci[:, None, :] + offs[None], nc)  # (k,27,3)
            idx = cells[nb[..., 0], nb[..., 1], nb[..., 2]].reshape(len(cand), -1)  # (k,27*cap)
            d = pos[idx] - cand[:, None, :]
            d -= L * np.round(d / L)
            r2 = (d * d).sum(-1)
            if not (r2 < md2).any():  # NaN (empty slot) compares False
                break
        else:
            raise SystemExit(
                f"random placement: molecule {len(species)} not placed after "
                f"{MAX_TRIALS_RANDOM} trials (min_dist {min_dist} too large for this density)"
            )
        trials_total += t + 1
        for a in range(len(cand)):
            i, j, k = ci[a]
            if fill[i, j, k] >= cap:
                raise SystemExit("random placement: cell capacity exceeded (bug)")
            cells[i, j, k, fill[i, j, k]] = n + a
            fill[i, j, k] += 1
        pos[n : n + len(cand)] = cand
        n += len(cand)
        species.extend(sym)
    print(f"    random placement: {len(is_ch4)} molecules, {trials_total} trials "
          f"({trials_total / len(is_ch4):.2f}/molecule), min_dist {min_dist} Å")
    return np.array(species), pos[:n]


# ── system assembly ──────────────────────────────────────────────────────────
def build_system(
    num_ch4: int, a: float, b: float, c: float, variant: str, seed: int,
    min_dist: float = MIN_DIST_RANDOM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (species (N,), positions (N,3)) for one CH4/O2 system.

    variant: 'splited' (CH4 x>0, O2 x<0), 'cluster' (CH4 in a corner,
             O2 uniform), 'mixed' (both uniform, interleaved on a lattice) or
             'random' (random centres/orientations, min_dist, in [0, L)^3).
    Uses one RNG stream `seed` for all geometry decisions.
    """
    geom = np.random.RandomState(seed)
    ch4_sym, ch4_local = ch4_geometry()
    o2_sym, o2_local = o2_geometry()
    max_r = max(max_radius(ch4_local), max_radius(o2_local)) + 0.5

    num_o2 = 2 * num_ch4

    def rot(m: int) -> np.ndarray:
        return ROTATIONS_24[geom.randint(0, len(ROTATIONS_24), size=m)]

    if variant == "cluster":
        # CH4 concentrated in a [0, f*side] corner; O2 uniform in the full box.
        f = CLUSTER_FRACTION
        ch4_centers = grid_full_box(num_ch4, a * f, b * f, c * f, max_r, geom)
        o2_centers = grid_full_box(num_o2, a, b, c, max_r, geom)
        ch4_atoms = _place_molecules(rot(num_ch4), ch4_local, ch4_centers)
        o2_atoms = _place_molecules(rot(num_o2), o2_local, o2_centers)
        species = np.array(ch4_sym * num_ch4 + o2_sym * num_o2)
        positions = np.vstack([ch4_atoms, o2_atoms])

    elif variant == "splited":
        # CH4 at x>0, O2 at x<0; coordinates centred at the origin.
        ha, hb, hc = a / 2.0, b / 2.0, c / 2.0
        if ha - 2.0 * max_r <= 0:
            raise SystemExit("Box too small in x for split placement.")
        o2_centers = grid_in_range(
            num_o2,
            (-ha + max_r, -max_r, -hb + max_r, hb - max_r, -hc + max_r, hc - max_r),
            geom,
        )
        ch4_centers = grid_in_range(
            num_ch4,
            (max_r, ha - max_r, -hb + max_r, hb - max_r, -hc + max_r, hc - max_r),
            geom,
        )
        ch4_atoms = _place_molecules(rot(num_ch4), ch4_local, ch4_centers)
        o2_atoms = _place_molecules(rot(num_o2), o2_local, o2_centers)
        species = np.array(ch4_sym * num_ch4 + o2_sym * num_o2)
        positions = np.vstack([ch4_atoms, o2_atoms])

    elif variant == "mixed":
        # Both species uniform across the whole box, interleaved by a shuffle.
        total = num_ch4 + num_o2
        centers = grid_full_box(total, a, b, c, max_r, geom)
        is_ch4 = np.zeros(total, dtype=bool)
        is_ch4[:num_ch4] = True
        is_ch4 = is_ch4[geom.permutation(total)]
        ch4_centers = centers[is_ch4]
        o2_centers = centers[~is_ch4]
        ch4_atoms = _place_molecules(rot(len(ch4_centers)), ch4_local, ch4_centers)
        o2_atoms = _place_molecules(rot(len(o2_centers)), o2_local, o2_centers)
        # keep species aligned with the interleaved center order
        species_blocks: List[str] = []
        positions_blocks: List[np.ndarray] = []
        ci = oi = 0
        for flag in is_ch4:
            if flag:
                species_blocks.extend(ch4_sym)
                positions_blocks.append(ch4_atoms[ci * 5 : (ci + 1) * 5])
                ci += 1
            else:
                species_blocks.extend(o2_sym)
                positions_blocks.append(o2_atoms[oi * 2 : (oi + 1) * 2])
                oi += 1
        species = np.array(species_blocks)
        positions = np.vstack(positions_blocks)

    elif variant == "random":
        is_ch4 = np.zeros(num_ch4 + num_o2, dtype=bool)
        is_ch4[:num_ch4] = True
        is_ch4 = is_ch4[geom.permutation(len(is_ch4))]
        species, positions = random_placement(is_ch4, (a, b, c), min_dist, geom)

    else:
        raise SystemExit(f"Unknown variant: {variant}")

    return species, positions


def build_momenta(species: np.ndarray, seed: int, temperature_K: float) -> np.ndarray:
    """Maxwell-Boltzmann momenta at `temperature_K` with per-atom masses, centre-of-mass
    momentum removed (ASE units amu*A/t_ase, what ASE's `momenta` column means).
    Gaussians come from a SEPARATE frozen RNG stream (see module docstring),
    independent of the geometry stream, so positions stay bit-exact."""
    from ase import Atoms
    from ase.md.velocitydistribution import Stationary

    try:  # ASE >= 3.29 (MaxwellBoltzmannDistribution is a deprecated alias of it)
        from ase.md.velocitydistribution import thermalize_momenta as _mb
    except ImportError:
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution as _mb

    atoms = Atoms(symbols=list(species))
    rng = np.random.RandomState(seed + MOMENTA_STREAM_OFFSET)
    _mb(atoms, temperature_K=temperature_K, rng=rng)
    Stationary(atoms)
    return atoms.get_momenta()


def write_xyz(
    out_path: Path,
    species: np.ndarray,
    positions: np.ndarray,
    momenta: np.ndarray,
    a: float,
    b: float,
    c: float,
    temperature_K: float = TEMPERATURE,
) -> None:
    n = len(species)
    header = (
        f'Lattice="{a:.1f} 0.0 0.0 0.0 {b:.1f} 0.0 0.0 0.0 {c:.1f}" '
        f"Properties=species:S:1:pos:R:3:momenta:R:3 "
        f'T_K={temperature_K:g} pbc="{PBC}"'
    )
    rec = np.empty(
        n,
        dtype=[
            ("s", "U2"),
            ("x", "f8"),
            ("y", "f8"),
            ("z", "f8"),
            ("px", "f8"),
            ("py", "f8"),
            ("pz", "f8"),
        ],
    )
    rec["s"] = species
    rec["x"], rec["y"], rec["z"] = positions[:, 0], positions[:, 1], positions[:, 2]
    rec["px"], rec["py"], rec["pz"] = momenta[:, 0], momenta[:, 1], momenta[:, 2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"{n}\n")
        f.write(header + "\n")
        np.savetxt(f, rec, fmt=ATOM_FMT)


_Z = {"H": 1, "C": 6, "O": 8}


def write_npz(
    out_path: Path, species: np.ndarray, positions: np.ndarray, a: float, b: float, c: float
) -> None:
    """Binary twin of the .xyz for large systems: positions rounded to the same
    8 decimals the .xyz text carries (np.round(x, 8) == parsed text, verified
    bit-for-bit on 1024k), so .npz and .xyz load to identical tensors; plus
    atomic numbers, cell, pbc. No momenta (MD engines re-draw them). Loads in
    seconds where a multi-GB text .xyz takes minutes and tens of GB to parse."""
    numbers = np.zeros(len(species), dtype=np.uint8)
    for sym, z in _Z.items():
        numbers[species == sym] = z
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        positions=np.round(positions, 8),
        numbers=numbers,
        cell=np.diag([a, b, c]).astype(np.float64),
        pbc=np.array([True, True, True]),
    )


def generate_one(
    num_ch4: int,
    box: float,
    out_path: Path,
    variant: str,
    seed: int,
    temperature_K: float,
    fmt: str = "xyz",
    min_dist: float = MIN_DIST_RANDOM,
) -> int:
    """Write <out_path>.xyz and/or its .npz twin (fmt: xyz | npz | both)."""
    species, positions = build_system(num_ch4, box, box, box, variant, seed, min_dist)
    if fmt in ("npz", "both"):
        write_npz(out_path.with_suffix(".npz"), species, positions, box, box, box)
    if fmt in ("xyz", "both"):
        momenta = build_momenta(species, seed, temperature_K)
        write_xyz(
            out_path.with_suffix(".xyz"), species, positions, momenta, box, box, box,
            temperature_K,
        )
    return len(species)


# ── CLI ──────────────────────────────────────────────────────────────────────
def main() -> None:
    p = argparse.ArgumentParser(description="Version-independent CH4/O2 generator")
    p.add_argument(
        "--sizes",
        nargs="*",
        type=int,
        default=None,
        help="Target sizes in thousands (default: all in the table)",
    )
    p.add_argument(
        "--variants",
        nargs="*",
        default=DEFAULT_VARIANTS,
        choices=["splited", "cluster", "mixed", "random"],
        help="Default: splited (normal density). 'cluster' is an "
        "opt-in extreme imbalance artifact (overlapping). 'random' = random "
        "mixed placement (uniform density, random orientations, --min-dist).",
    )
    p.add_argument(
        "--min-dist",
        type=float,
        default=MIN_DIST_RANDOM,
        help="[random] min atom-atom distance between different molecules, Å",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / ".." / "baselines",
    )
    p.add_argument(
        "--overwrite", action="store_true", help="Regenerate files that already exist"
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=TEMPERATURE,
        help="Maxwell-Boltzmann temperature of the momenta, K (also the header T_K)",
    )
    p.add_argument(
        "--format",
        choices=["xyz", "npz", "both"],
        default="xyz",
        help="xyz (default, checksummed text), npz (binary positions/numbers/"
        "cell; use for multi-million-atom sizes) or both",
    )
    # single-system mode
    p.add_argument(
        "--single",
        action="store_true",
        help="Generate one custom system (needs --num-c/--box/--out)",
    )
    p.add_argument("--num-c", type=int, help="[single] number of CH4 molecules")
    p.add_argument("--box", type=float, help="[single] cubic box side (Å)")
    p.add_argument(
        "--variant",
        default="splited",
        choices=["splited", "cluster", "mixed", "random"],
        help="[single]",
    )
    p.add_argument("--out", type=Path, help="[single] output path")
    p.add_argument("--seed", type=int, help="[single] RNG seed override")
    args = p.parse_args()

    if args.single:
        if args.num_c is None or args.box is None or args.out is None:
            p.error("--single requires --num-c, --box and --out")
        seed = args.seed if args.seed is not None else default_seed(args.variant)
        n = generate_one(
            args.num_c, args.box, args.out, args.variant, seed, args.temperature,
            args.format, args.min_dist,
        )
        print(f"Wrote {args.out}  ({n} atoms)")
        return

    sizes = args.sizes if args.sizes is not None else SIZES_K
    out_dir: Path = args.out_dir.resolve()
    print(f"Output dir: {out_dir}")
    for k in sizes:
        num_ch4, box, expected = _size_params(k)
        for variant in args.variants:
            out_path = out_dir / f"ch4_{k}k_{variant}.xyz"
            exts = {"xyz": [".xyz"], "npz": [".npz"], "both": [".xyz", ".npz"]}
            targets = [out_path.with_suffix(e) for e in exts[args.format]]
            if all(t.exists() for t in targets) and not args.overwrite:
                print(f"  SKIP (exists): {', '.join(t.name for t in targets)}")
                continue
            seed = default_seed(variant)
            n = generate_one(
                num_ch4, box, out_path, variant, seed, args.temperature, args.format,
                args.min_dist,
            )
            status = "OK" if n == expected else f"WARN expected {expected}"
            print(
                f"  {targets[0].stem + '.' + args.format:28s} {num_ch4:>7d} CH4  box {box:>3g}Å  "
                f"{n:>9d} atoms  [{status}]"
            )


if __name__ == "__main__":
    main()
