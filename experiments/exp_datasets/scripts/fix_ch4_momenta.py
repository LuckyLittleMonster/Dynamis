#!/usr/bin/env python3
"""fix_ch4_momenta.py — give existing CH4/O2 .xyz files Maxwell-Boltzmann momenta.

Files written by 03_generate_ch4.py before 2026-11-25 carry momenta drawn as
N(0, 0.5) for every atom, independent of mass (~1379 K), while the header says
T_K=298. This tool rewrites ONLY the momenta columns, without regenerating the
positions:

  * the comment line (Lattice / Properties / T_K / pbc) and every atom line's
    species + position text are copied verbatim (positions stay bit-identical),
  * momenta are replaced by Maxwell-Boltzmann momenta at the file's T_K with
    per-atom masses and the centre-of-mass momentum removed, drawn by
    03_generate_ch4.build_momenta from the same seeded RNG stream the fixed
    generator uses (seed 42 for `splited`, 43 for `cluster`, + offset), so the
    output is byte-identical to what the fixed generator would write.

Outputs go to a separate directory (same file names); existing outputs are not
overwritten unless --overwrite.

    python fix_ch4_momenta.py /path/to/baselines/ch4_*_splited.xyz \
        --out-dir <out_dir>
"""

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gen_ch4", _HERE / "03_generate_ch4.py")
gen = importlib.util.module_from_spec(_spec)
sys.modules["gen_ch4"] = gen
_spec.loader.exec_module(gen)

PROPS = "Properties=species:S:1:pos:R:3:momenta:R:3"
PREFIX_LEN = 2 + 3 * 14  # "%-2s%14.8f%14.8f%14.8f": species + positions
MOM_FMT = "%14.8f%14.8f%14.8f"


def default_seed(path: Path) -> int:
    if "_cluster" in path.name:
        return gen.SEED_CLUSTER
    if "_splited" in path.name:
        return gen.SEED_SPLITED
    raise ValueError(f"{path.name}: cannot infer variant seed; pass --seed")


def fix_file(src: Path, dst: Path, seed: int, temperature_K: float = None) -> dict:
    with open(src, encoding="utf-8") as f:
        n = int(f.readline())
        comment = f.readline().rstrip("\n")
        lines = [f.readline().rstrip("\n") for _ in range(n)]
        if f.read().strip():
            raise ValueError(f"{src.name}: multi-frame or trailing data, not supported")
    if PROPS not in comment:
        raise ValueError(f"{src.name}: unexpected Properties in header: {comment}")
    m = re.search(r"\bT_K=([0-9.eE+-]+)", comment)
    if temperature_K is None:
        if m is None:
            raise ValueError(f"{src.name}: no T_K in header; pass --temperature")
        temperature_K = float(m.group(1))
    elif m is None or float(m.group(1)) != temperature_K:
        raise ValueError(f"{src.name}: --temperature differs from header T_K")
    for i, ln in enumerate(lines):
        if len(ln) != PREFIX_LEN + 42 or len(ln.split()) != 7:
            raise ValueError(f"{src.name}: atom line {i} not in the generator's fixed-width format")
    species = np.array([ln[:2].strip() for ln in lines])
    momenta = gen.build_momenta(species, seed, temperature_K)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{n}\n{comment}\n")
        for ln, p in zip(lines, momenta):
            f.write(ln[:PREFIX_LEN] + MOM_FMT % (p[0], p[1], p[2]) + "\n")
    tmp.replace(dst)
    return {"n": n, "T_K": temperature_K, "seed": seed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", type=Path, help="CH4 .xyz files")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None, help="override the variant seed")
    ap.add_argument("--temperature", type=float, default=None, help="must equal header T_K")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    for src in args.inputs:
        dst = args.out_dir / src.name
        if dst.resolve() == src.resolve():
            sys.exit(f"refusing to write onto the input file {src}")
        if dst.exists() and not args.overwrite:
            print(f"SKIP (exists): {dst}")
            continue
        seed = args.seed if args.seed is not None else default_seed(src)
        info = fix_file(src, dst, seed, args.temperature)
        print(f"{src.name:28s} {info['n']:>9d} atoms  T_K={info['T_K']:g}  seed={seed} -> {dst}")


if __name__ == "__main__":
    main()
