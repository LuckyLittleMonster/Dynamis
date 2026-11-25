"""GPU-time breakdown of one uma-s-1p2 energy+forces predict by MODEL COMPONENT (compiled).

Method
* Inductor kernel names are rewritten at codegen time: every generated Triton kernel gets a
  component tag ``c<TAG>`` in its name, derived from the FX ``stack_trace`` of the nodes it fuses
  (majority vote over origins). Caches are disabled so every kernel is regenerated.
* Kernels launched inside ``dynamis::uma_edge_block[_bwd]`` (fused path) or fairchem custom ops are
  attributed through their CPU ancestors; extern GEMMs (aten::mm / addmm / bmm launched by inductor)
  by their input shapes (rows == E -> edge-level, rows == N -> node-level) with flops.
* fwd / bwd: CPU ancestor ``CompiledFunctionBackward`` / ``autograd::engine`` = backward.
* GPU busy = union of kernel/memcpy/memset intervals; wall = the same predict timed unprofiled.

    TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python benchmarks/uma_fused/profile_e2e_components.py \
        --system ch4_2k_splited --path v3 [--no-tf32] [--json logs/x.json]
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import e2e_forces as E  # noqa: E402

# ---------------------------------------------------------------- inductor kernel tagging
RULES = [  # (tag, substrings of the FX stack trace); first match wins (block children first)
    ("EDGE", ["self.edge_wise(", "_forward_chunk_fused"]),
    ("NORM", ["self.norm_1(", "self.norm_2(", "x_message = self.norm("]),
    ("FFN", ["self.atom_wise("]),
    ("BAL", ["self.balance_channels("]),
    ("EDE", ["self.edge_degree_embedding("]),
    ("RAD", ["get_layer_radial_emb", "_unified_radial_mlp"]),
    ("WIG", ["_get_rotmat_and_wigner", "prepare_wigner"]),
    ("GRAPH", ["_generate_graph"]),
    ("EPREP", ["self.envelope(", "self.distance_expansion(", "self.source_embedding(",
               "self.target_embedding(", "x_edge = torch.cat", "wigner_inv * edge_envelope",
               "/ self.cutoff"]),
    ("EMB", ["csd_embedding", "sphere_embedding", "x_message[:, 0, :]", "set_MOLE",
             "sys_node_embedding", "torch.zeros("]),
    ("HEAD", ["energy_block", "compute_energy", "outputs.py", "compute_forces"]),
]
NAMES = {
    "EDGE": "edge blocks (fused / stock SO2 path)", "NORM": "node: RMSNorm (norm_1/2, final)",
    "FFN": "node: atom_wise FFN (grid MLP)", "BAL": "node: balance_channels",
    "EDE": "edge_degree_embedding", "RAD": "radial MLPs (4 layers, batched)",
    "WIG": "Wigner / rotation matrices", "GRAPH": "graph: edge vectors", "EPREP": "edge embedding prep (dist/envelope/src-tgt emb)",
    "EMB": "atom / charge-spin embedding", "HEAD": "energy head + reduce", "UNK": "inductor, untagged",
}
TAG_STATS = Counter()
TAG_DEBUG = {}


def classify_stack(st):
    if not st:
        return None
    for tag, keys in RULES:
        if any(k in st for k in keys):
            return tag
    return "UNK"


def patch_inductor():
    import torch._inductor.codegen.triton as T
    orig = T.get_fused_kernel_name

    def tagged(node_schedule, descriptive_names):
        name = orig(node_schedule, descriptive_names)
        votes = Counter()
        nost = 0
        for n in node_schedule:
            node = getattr(n, "node", None)
            for o in (getattr(node, "origins", None) or ()):
                t = classify_stack(o.meta.get("stack_trace"))
                if t is None:
                    nost += 1
                    fw = o.meta.get("fwd_source_fn_stack") or o.meta.get("from_node")
                    t = "NOST"
                votes[t] += 1
        real = Counter({k: v for k, v in votes.items() if k != "NOST"})
        tag = real.most_common(1)[0][0] if real else "UNK"
        TAG_STATS[tag] += 1
        key = f"c{tag}_{name}"
        TAG_DEBUG[key] = dict(votes)
        return key

    T.get_fused_kernel_name = tagged


# ---------------------------------------------------------------- profile analysis
GEMM_OPS = ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::_scaled_mm")


def ancestors(ev):
    e = ev.cpu_parent
    while e is not None:
        yield e
        e = e.cpu_parent


def is_gemm_kernel(name):
    n = name.lower()
    return any(k in n for k in ("gemm", "nvjet", "cublas", "cutlass", "sm100_xmma", "xmma", "s16816", "sgemm"))


def analyze(prof, N, E):
    rows = defaultdict(lambda: [0.0, 0])   # (comp, phase, kernel, extra) -> [us, count]
    gemm = defaultdict(lambda: [0.0, 0, 0.0])
    for ev in prof.events():
        if ev.device_type != torch.autograd.DeviceType.CPU or not ev.kernels:
            continue
        anc = [a.name for a in ancestors(ev)] + [ev.name]
        phase = "bwd" if any(("Backward" in a) or a.startswith("autograd::engine") for a in anc) else "fwd"
        comp = None
        if any(a.startswith("dynamis::uma_edge_block") for a in anc):
            comp = "EDGE"
        elif any(a.startswith("dynamis::ede_") for a in anc):
            comp = "EDE"
        elif any(a.startswith("fairchem::") or "wigner" in a.lower() and "::" in a for a in anc):
            comp = "EDGE?"
        gemm_ev = next((a for a in [ev] + list(ancestors(ev)) if a.name in GEMM_OPS), None)
        for k in ev.kernels:
            name, dur = k.name, k.duration
            extra = ""
            c = comp
            m = re.search(r"_c([A-Z]+)_", name)
            if c is None and m:
                c = m.group(1)
            if c is None and name.startswith("Memcpy") or name.startswith("Memset"):
                c = "MEM"
            if c is None and gemm_ev is not None:
                sh = gemm_ev.input_shapes
                extra = str(sh)
                rows_ = sh[0][0] if sh and sh[0] else -1
                if gemm_ev.name in ("aten::addmm",):
                    rows_ = sh[1][0] if len(sh) > 1 and sh[1] else -1
                fl = 0.0
                try:
                    if gemm_ev.name == "aten::mm":
                        fl = 2.0 * sh[0][0] * sh[0][1] * sh[1][1]
                    elif gemm_ev.name == "aten::addmm":
                        fl = 2.0 * sh[1][0] * sh[1][1] * sh[2][1]
                    elif gemm_ev.name in ("aten::bmm", "aten::baddbmm"):
                        a, b = (sh[0], sh[1]) if gemm_ev.name == "aten::bmm" else (sh[1], sh[2])
                        fl = 2.0 * a[0] * a[1] * a[2] * b[2]
                except Exception:
                    pass
                if "epilogue" in name or "splitKreduce" in name:
                    fl = 0.0   # flops belong to the GEMM kernel of the same op
                c = "GEMM_E" if rows_ % E == 0 and rows_ >= E else ("GEMM_N" if rows_ % N == 0 and rows_ >= N else "GEMM_O")
                g = gemm[(c, phase, name, extra)]
                g[0] += dur
                g[1] += 1
                g[2] += fl
            if c is None:
                if name.startswith("triton_"):
                    c = "INDUCTOR_UNTAGGED"
                elif is_gemm_kernel(name):
                    c = "GEMM_?"
                elif any(s in name.lower() for s in ("fill", "copy", "cat", "elementwise", "reduce", "index")):
                    c = "ATEN_MISC"
                else:
                    c = "OTHER"
            rows[(c, phase, name, extra)][0] += dur
            rows[(c, phase, name, extra)][1] += 1
    return rows, gemm


def busy_union(prof):
    iv = []
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CPU or ev.is_user_annotation:
            continue
        iv.append((ev.time_range.start, ev.time_range.end))
    iv.sort()
    busy, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    span = (iv[-1][1] - iv[0][0]) if iv else 0.0
    return busy, span, len(iv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--path", default="v3", choices=("fairchem",) + tuple(E.PATHS))
    ap.add_argument("--no-tf32", action="store_true")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--nprof", type=int, default=3, help="predicts inside the profiled window")
    ap.add_argument("--json", default=None)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--graph", default="none", choices=("none", "static", "cap"),
                    help="v3 CUDA-graph mode of the fused op (as e2e_forces.py --graph)")
    ap.add_argument("--epoch", action="store_true", help="set_topology_epoch(0) (as e2e_forces.py --epoch)")
    ap.add_argument("--host-timing", action="store_true",
                    help="only: host (CPU) time per predict spent inside the fused edge op fwd/bwd impls (no profiler)")
    args = ap.parse_args()
    tf32 = not args.no_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    patch_inductor()
    compile_ = not args.eager
    pred, data = E.load(args.system, compile_, tf32)
    if args.path != "fairchem":
        E.patch(pred, use_op=compile_, path=args.path,
                cuda_graph={"none": False, "static": True, "cap": "cap"}[args.graph])
    if args.epoch:
        from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch
        set_topology_epoch(0)
    N, Ne = data.pos.shape[0], data.edge_index.shape[1]
    print(f"{args.system}: N={N} E={Ne} path={args.path} graph={args.graph} epoch={args.epoch} tf32={tf32} "
          f"compile={compile_}", flush=True)

    def run():
        o = pred.predict(data.clone())
        return o["energy"], o["forces"]

    t0 = time.time()
    run()
    torch.cuda.synchronize()
    print(f"first predict {time.time() - t0:.1f} s", flush=True)
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(args.iters):
            run()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) / args.iters * 1e3)
    wall = min(ts)
    if args.host_timing:
        from dynamis_model.nnp.uma_fused.fused_block_v3 import FusedEdgeBlockV3
        acc = defaultdict(float)
        for nm in ("fwd_impl", "bwd_impl"):
            f0 = getattr(FusedEdgeBlockV3, nm)

            def w(*a, _f=f0, _n=nm, **kw):
                t = time.perf_counter()
                r = _f(*a, **kw)
                acc[_n] += time.perf_counter() - t
                return r
            setattr(FusedEdgeBlockV3, nm, staticmethod(w))
        for _ in range(2):
            run()
        torch.cuda.synchronize()
        acc.clear()
        t = time.perf_counter()
        hs = []
        for _ in range(args.iters):
            t1 = time.perf_counter()
            run()
            hs.append(time.perf_counter() - t1)   # host return time of predict (predict syncs at .cpu()?)
        torch.cuda.synchronize()
        tw = (time.perf_counter() - t) / args.iters * 1e3
        print(f"host timing: wall {tw:.2f} ms/predict; host in edge fwd_impl {acc['fwd_impl'] / args.iters * 1e3:.2f} ms, "
              f"bwd_impl {acc['bwd_impl'] / args.iters * 1e3:.2f} ms per predict (4 blocks)")
        return
    print(f"ms/predict: {wall:.2f} (reps {', '.join(f'{x:.2f}' for x in ts)})", flush=True)

    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        torch.cuda.synchronize()
        tp = time.perf_counter()
        for _ in range(args.nprof):
            run()
        torch.cuda.synchronize()
        tp = (time.perf_counter() - tp) / args.nprof * 1e3
    k = args.nprof
    rows, gemm = analyze(prof, N, Ne)
    busy, span, nk = busy_union(prof)
    tot = sum(v[0] for v in rows.values()) / k / 1e3
    print(f"profiled wall {tp:.2f} ms/predict; GPU busy (union) {busy / k / 1e3:.2f} ms, kernel sum {tot:.2f} ms, "
          f"span {span / k / 1e3:.2f} ms, {nk / k:.0f} device events/predict; unprofiled wall {wall:.2f} -> "
          f"idle {wall - busy / k / 1e3:.2f} ms")
    comp = defaultdict(lambda: [0.0, 0.0])
    for (c, ph, name, extra), (us, cnt) in rows.items():
        comp[c][0 if ph == "fwd" else 1] += us / k / 1e3
    print(f"\n{'component':<40s} {'fwd ms':>8s} {'bwd ms':>8s} {'total':>8s} {'% busy':>7s}")
    for c, (f, b) in sorted(comp.items(), key=lambda kv: -sum(kv[1])):
        print(f"{c + ' ' + NAMES.get(c, ''):<40.40s} {f:8.2f} {b:8.2f} {f + b:8.2f} {100 * (f + b) / (busy / k / 1e3):6.1f}%")
    print("\ntop kernels (ms/predict):")
    for (c, ph, name, extra), (us, cnt) in sorted(rows.items(), key=lambda kv: -kv[1][0])[:45]:
        print(f"  {us / k / 1e3:7.3f} x{cnt // k:<3d} {c:<8s} {ph} {name[:95]} {extra[:80]}")
    print("\nGEMMs (extern, by shape):")
    for (c, ph, name, extra), (us, cnt, fl) in sorted(gemm.items(), key=lambda kv: -kv[1][0])[:25]:
        tfs = fl / (us * 1e-6) / 1e12 if us else 0
        print(f"  {us / k / 1e3:7.3f} x{cnt // k:<3d} {tfs:6.1f} TF/s {c:<7s} {ph} {name[:60]} {extra[:90]}")
    print("\ninductor tag stats:", dict(TAG_STATS))
    if args.json:
        out = dict(system=args.system, path=args.path, tf32=tf32, N=N, E=Ne, wall=wall, reps=ts, prof_wall=tp,
                   busy=busy / k / 1e3, span=span / k / 1e3,
                   comp={c: v for c, v in comp.items()},
                   kernels=[[c, ph, name, extra, us / k / 1e3, cnt // k] for (c, ph, name, extra), (us, cnt) in rows.items()],
                   gemm=[[c, ph, name, extra, us / k / 1e3, cnt // k, fl / k] for (c, ph, name, extra), (us, cnt, fl) in gemm.items()],
                   tag_debug=TAG_DEBUG)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    if os.environ.get("TRACE"):
        prof.export_chrome_trace(os.environ["TRACE"])


if __name__ == "__main__":
    main()
