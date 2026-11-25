"""Turn logs/prof_<path>_<sys>[_fp32].json (profile_e2e_components.py) into markdown tables.

Extern GEMMs are mapped to components by their (E / N normalised) shapes; see SHAPE_RULES.
    python benchmarks/uma_fused/summarize_profile_components.py logs/prof_*.json
"""
import json
import re
import sys
from collections import defaultdict

ORDER = ["EDGE core", "EDGE glue", "RAD", "WIG", "EDE", "NORM", "FFN", "BAL", "EMB+EPREP+GRAPH", "HEAD",
         "MEM", "outside-graph misc", "other"]
LABEL = {
    "EDGE core": "edge blocks: kernels", "EDGE glue": "edge blocks: aten glue in op (casts/gathers/fills)",
    "RAD": "radial MLPs (4 layers)", "WIG": "Wigner / rotation", "EDE": "edge_degree_embedding",
    "NORM": "node: RMSNorm", "FFN": "node: FFN (scalar MLP gate + SO3 linears)", "BAL": "node: balance_channels",
    "EMB+EPREP+GRAPH": "embeddings + edge-feature prep + edge vectors", "HEAD": "energy head",
    "MEM": "memcpy / memset", "outside-graph misc": "aten outside compiled graph (predict wrapper, glue)",
    "other": "other",
}
# (regex on normalised shapes, component).  First match wins.  "E" = n_edges, "N" = n_atoms.
SHAPE_RULES = [
    (r"1536|\[E, 288\], \[288, 512\]|\[E, 512\], \[512, 288\]", "RAD"),
    (r"\[E, 288\], \[288, 128\]|\[E, 128\], \[128, 288\]|\[E, 128\], \[128, 384\]|\[E, 384\], \[384, 128\]"
     r"|\[E, 4, 12\]|\[E, 12, 4\]|\[E, 3, 9\]|\[E, 9, 3\]|\[E, 9, 128\], \[E, 128, 3\]", "EDE"),
    (r"\[E, 128\], \[128, 128\]", "RAD|EDE"),       # 4 radial hidden layers + 1 EDE hidden layer, split 4:1
    (r"\[E, 256\], \[256, 25\]|\[E, 25\], \[25, 256\]", "WIG"),
    (r"\[E, 3\], \[3, 3\]|\[3, E\]|\[3, 3\], \[3, 3\]", "EMB+EPREP+GRAPH"),
    (r"\[N, 1, 128\], \[N, 128, 256\]|\[N, 1, 256\], \[N, 256, 128\]|\[9, N, 128\]", "FFN"),
    (r"\[N\*128, 9\]", "NORM"),
    (r"\[N, 128\], \[128, 128\]|\[N, 128\], \[128, 1\]|\[N, 1\], \[1, 128\]", "HEAD"),
    (r"\[1, 384\]", "EMB+EPREP+GRAPH"),
    (r"E", "EDGE core"),                          # remaining edge-row GEMMs: stock SO2 convolutions
]
TAGMAP = {"EDGE": "EDGE core", "EPREP": "EMB+EPREP+GRAPH", "EMB": "EMB+EPREP+GRAPH", "GRAPH": "EMB+EPREP+GRAPH",
          "MEM": "MEM", "ATEN_MISC": "outside-graph misc", "OTHER": "outside-graph misc", "UNK": "other",
          "INDUCTOR_UNTAGGED": "other", "GEMM_?": "other"}


GPU_PACK_PREFIX = ("seg_scatter", "greedy", "fill(")   # gpu_pack.py nvcc kernels (topology rebuilds only)


def norm_shape(s, N, E):
    s = s.replace(str(N * 128), "N*128")
    for k in (4, 3, 2):
        s = s.replace(str(k * E), f"{k}E")
    return s.replace(str(E), "E").replace(str(N), "N")


def comp_of(c, name, extra, N, E):
    if c in ("GEMM_E", "GEMM_N", "GEMM_O"):
        sh = norm_shape(extra, N, E)
        for rx, comp in SHAPE_RULES:
            if re.search(rx, sh):
                return comp, sh
        return "other", sh
    if name.startswith("wigner_"):   # fairchem umas_fast_gpu Triton edge kernels
        return "EDGE core", ""
    if c == "EDGE":
        if name.startswith(("void at::native", "Memcpy", "Memset", "void at_cuda_detail", "_gather_half",
                            "_gather_cast")) or name.startswith(GPU_PACK_PREFIX):
            return "EDGE glue", ""
        return "EDGE core", ""
    return TAGMAP.get(c, c), ""


def load(path):
    d = json.load(open(path))
    N, E = d["N"], d["E"]
    comp = defaultdict(lambda: [0.0, 0.0])
    items = defaultdict(lambda: [0.0, 0.0, 0, ""])  # (comp, kernel short) -> fwd, bwd, count, shape
    gflop = {}
    for c, ph, name, extra, ms, cnt in d["kernels"]:
        cc, sh = comp_of(c, name, extra, N, E)
        parts = [(cc, 1.0)] if cc != "RAD|EDE" else [("RAD", 0.8), ("EDE", 0.2)]
        for cc2, w in parts:
            comp[cc2][0 if ph == "fwd" else 1] += ms * w
            key = (cc2, name[:70], sh)
            items[key][0 if ph == "fwd" else 1] += ms * w
            items[key][2] += cnt
    for c, ph, name, extra, ms, cnt, fl in d["gemm"]:
        cc, sh = comp_of(c, name, extra, N, E)
        gflop[(name[:70], sh, ph)] = (ms, fl)
    d["comp"], d["items"], d["gflop"] = comp, items, gflop
    return d


def table(fc, v3):
    out = []
    out.append(f"| component | fairchem fwd | bwd | sum | v3 fwd | bwd | sum |")
    out.append("|---|---|---|---|---|---|---|")
    tot = [0] * 6
    for c in ORDER:
        a, b = fc["comp"].get(c, [0, 0]), v3["comp"].get(c, [0, 0])
        if sum(a) + sum(b) < 0.005:
            continue
        row = [a[0], a[1], sum(a), b[0], b[1], sum(b)]
        tot = [x + y for x, y in zip(tot, row)]
        out.append(f"| {LABEL[c]} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
    out.append("| **GPU kernel sum** | " + " | ".join(f"**{x:.2f}**" for x in tot) + " |")
    for lbl, key in (("GPU busy (union)", "busy"),):
        out.append(f"| {lbl} | | | {fc[key]:.2f} | | | {v3[key]:.2f} |")
    out.append(f"| host gaps (wall - busy) | | | {fc['wall'] - fc['busy']:.2f} | | | {v3['wall'] - v3['busy']:.2f} |")
    out.append(f"| **wall ms/predict (unprofiled, best of 3x10)** | | | **{fc['wall']:.2f}** | | | **{v3['wall']:.2f}** |")
    return "\n".join(out)


def table1(v3):
    """single-path table (no fairchem run): fwd / bwd / sum / % of GPU busy"""
    out = ["| component | fwd | bwd | sum | % busy |", "|---|---|---|---|---|"]
    tot = [0] * 3
    for c in ORDER:
        b = v3["comp"].get(c, [0, 0])
        if sum(b) < 0.005:
            continue
        row = [b[0], b[1], sum(b)]
        tot = [x + y for x, y in zip(tot, row)]
        out.append(f"| {LABEL[c]} | " + " | ".join(f"{x:.2f}" for x in row) + f" | {100 * sum(b) / v3['busy']:.1f} |")
    out.append("| **GPU kernel sum** | " + " | ".join(f"**{x:.2f}**" for x in tot) + " | |")
    out.append(f"| GPU busy (union) | | | {v3['busy']:.2f} | |")
    out.append(f"| host gaps (wall - busy) | | | {v3['wall'] - v3['busy']:.2f} | |")
    out.append(f"| **wall ms/predict (unprofiled, best of 3x10)** | | | **{v3['wall']:.2f}** | |")
    return "\n".join(out)


def top_items(d, n=12, skip=("EDGE core", "EDGE glue")):
    rows = sorted(((v[0] + v[1], k, v) for k, v in d["items"].items() if k[0] not in skip), reverse=True)[:n]
    out = ["| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |", "|---|---|---|---|---|---|---|"]
    for t, (c, name, sh), v in rows:
        tf = ""
        for ph in ("fwd", "bwd"):
            g = d["gflop"].get((name, sh, ph))
            if g and g[1] and g[0]:
                tf += f"{ph} {g[1] / (g[0] * 1e-3) / 1e12:.0f} "
        out.append(f"| {t:.3f} | {c} | {v[0]:.3f} | {v[1]:.3f} | `{name[:60]}` | {sh[:60]} | {tf} |")
    return "\n".join(out)


def main():
    ds = {}
    single = [p for p in sys.argv[1:] if not re.search(r"prof_(\w+?)_(2k|16k)(_fp32)?\.json$", p)]
    for p in sys.argv[1:]:
        m = re.search(r"prof_(\w+?)_(2k|16k)(_fp32)?\.json$", p)
        if m:
            ds[(m.group(1), m.group(2), bool(m.group(3)))] = load(p)
    for p in single:      # any other json: single-path table
        d = load(p)
        print(f"\n### {p}: {d['system']} path {d['path']} tf32={d['tf32']} (N={d['N']}, E={d['E']}), ms/predict\n")
        print(table1(d))
        print(f"\nEdge-op kernels ({p}):\n")
        print(top_items(d, n=20, skip=tuple(c for c in ORDER if not c.startswith("EDGE"))))
        print(f"\nTop non-edge kernels ({p}):\n")
        print(top_items(d, n=15))
    for sysn in ("16k", "2k"):
        for fp32 in (True, False):
            fc, v3 = ds.get(("fairchem", sysn, fp32)), ds.get(("v3", sysn, fp32))
            if not (fc and v3):
                continue
            print(f"\n### {sysn} {'FP32' if fp32 else 'TF32'} (N={v3['N']}, E={v3['E']}), ms/predict\n")
            print(table(fc, v3))
            for nm, d in (("v3", v3), ("fairchem", fc)):
                print(f"\nTop non-edge kernels, {nm} {sysn} {'FP32' if fp32 else 'TF32'}:\n")
                print(top_items(d))


if __name__ == "__main__":
    main()
