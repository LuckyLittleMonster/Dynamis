"""NOTES_DET2.md: compare extern GEMM (in..., out) shas between processes grouped by forces"""
import sys, glob, hashlib
import numpy as np
fs = sorted(sum((glob.glob(a) for a in sys.argv[1:]), []))
D = {f: np.load(f) for f in fs}
groups = {}
for f, d in D.items():
    groups.setdefault(hashlib.sha1(d["F"][-1].tobytes()).hexdigest()[:8], []).append(f)
for g, l in groups.items():
    print("group", g, [x.split("/")[-1] for x in l])
reps = [D[l[0]] for l in groups.values()]
keys = [str(k) for k in reps[0]["ext_keys"]]
for k in keys:
    hs = [tuple(r["ext_" + k]) for r in reps]
    within = all(len({tuple(D[f]["ext_" + k]) for f in l}) == 1 for l in groups.values())
    shp = reps[0]["extshape_" + k]
    flags = []
    for i in range(len(hs[0])):
        flags.append("=" if len({h[i] for h in hs}) == 1 else "X")
    print(f"{k:28s} {' '.join(flags):10s} within-consistent {within} {list(shp)}")
