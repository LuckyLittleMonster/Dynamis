"""NOTES_DET2.md: group probe2 npz files by final forces, list per-stage shas in backward order."""
import sys, glob, hashlib
import numpy as np
fs = sorted(sum((glob.glob(a) for a in sys.argv[1:]), []))
D = {f: np.load(f) for f in fs}
def fsha(a): return hashlib.sha1(a.tobytes()).hexdigest()[:8]
groups = {}
for f, d in D.items():
    groups.setdefault(fsha(d["F"][-1]), []).append(f)
ref = None
for g, l in groups.items():
    d = D[l[0]]
    if ref is None: ref = d
    rel = np.linalg.norm(d["F"][-1] - ref["F"][-1]) / np.linalg.norm(ref["F"][-1])
    print(f"group {g}: n={len(l)} E {d['E'][-1]:.6f} F rel vs first group {rel:.3e} within-proc calls bitwise "
          f"{[np.array_equal(d['F'][k], d['F'][-1]) for k in range(len(d['F']))]}: {[x.split('/')[-1] for x in l]}")
order = ["dout", "x", "sz", "sg", "s1_dh", "s1_ddinv", "da0", "da1", "da2", "drad16", "dx", "dD", "ddinv", "dh_out"]
blocks = sorted({int(n.split("_")[0]) for n in ref["names"]}, reverse=True) if "names" in ref else []
reps = [D[l[0]] for l in groups.values()]
for b in blocks:
    for k in order:
        key = f"sha_{b}_{k}"
        if key not in ref: continue
        hs = [str(r[key]) for r in reps]
        # consistency within each group
        within = all(len({str(D[f][key]) for f in l}) == 1 for l in groups.values())
        extra = ""
        tk = f"t_{b}_{k}"
        if tk in ref and len(reps) > 1 and hs[0] != hs[1]:
            a, c = reps[0][tk].astype(np.float64), reps[1][tk].astype(np.float64)
            extra = f" rel {np.linalg.norm(a-c)/max(np.linalg.norm(c),1e-30):.3e} max {np.abs(a-c).max():.2e}"
        print(f"blk {b} {k:9s} {'SAME' if len(set(hs))==1 else 'DIFF'} within-group-consistent {within} {hs}{extra}")
