"""fp32ref agent: compare dist_bench --dump files against the fairchem FP32/FP64 references (make_ref_mixed.py).
usage: python cmp_ref_mixed.py <ref_dir> <dump_dir> [tags...]
Prints per (tag, system): dE (eV), dE/atom, forces rel ||dF||/||F_ref||, max |dF| (eV/A)."""
import glob
import os
import sys

import numpy as np

ref_dir, dump_dir = sys.argv[1], sys.argv[2]
tags = sys.argv[3:]
SYS = ["ch4_2k_mixed", "ch4_4k_mixed", "ch4_8k_mixed", "ch4_16k_mixed"]


def metrics(F, E, Fr, Er):
    d = F - Fr
    return E - Er, np.linalg.norm(d) / np.linalg.norm(Fr), np.abs(d).max()


refs = {}
for s in SYS:
    for p in ("fp32", "fp64"):
        f = os.path.join(ref_dir, f"{s}_{p}.npz")
        if os.path.exists(f):
            refs[(s, p)] = np.load(f)
if ("ch4_2k_mixed", "fp64") in refs:
    a, b = refs[("ch4_2k_mixed", "fp32")], refs[("ch4_2k_mixed", "fp64")]
    dE, fr, fm = metrics(a["forces"], float(a["energy"]), b["forces"], float(b["energy"]))
    print(f"FP32 ref vs FP64 ref (2k): dE {dE:+.4f} eV  forces rel {fr:.2e}  max {fm:.1e}")
if not tags:
    tags = sorted({os.path.basename(f).split("_ch4_")[0] for f in glob.glob(os.path.join(dump_dir, "*_ch4_*.npz"))})
print(f"{'tag':<10}{'system':<15}{'ref':<5}{'N':>6}{'dE eV':>10}{'dE/atom':>11}{'F rel':>10}{'F max':>9}")
for t in tags:
    for s in SYS:
        f = os.path.join(dump_dir, f"{t}_{s}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        assert (d["vid"] == np.arange(len(d["vid"]))).all()
        for p in ("fp32", "fp64"):
            if (s, p) not in refs:
                continue
            r = refs[(s, p)]
            dE, fr, fm = metrics(d["forces"], float(d["energy"]), r["forces"], float(r["energy"]))
            n = len(d["vid"])
            print(f"{t:<10}{s:<15}{p:<5}{n:>6}{dE:>+10.3f}{dE / n:>+11.2e}{fr:>10.2e}{fm:>9.1e}")
