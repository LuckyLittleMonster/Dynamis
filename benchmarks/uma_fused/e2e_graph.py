"""Host-gap study (NOTES_HOST.md): fused UMA-s predict, ungraphed vs whole-model CUDA graph (GraphedPredict).

    RAD_FOLD=1 python benchmarks/uma_fused/e2e_graph.py --system ch4_2k_splited --iters 20 [--perturb 0.05]
        [--fairchem] [--prof] [--syncs]
Always: --compile, v3 path, --graph cap, epoch 0 (as e2e_forces.py --compile --graph cap --epoch).
"""
import argparse
import os
import sys
import time
import traceback
import warnings

import torch

sys.path.insert(0, os.path.dirname(__file__))
import e2e_forces as E  # noqa: E402

from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch  # noqa: E402
from dynamis_model.nnp.uma_fused.graphed_predict import GraphedPredict  # noqa: E402

rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()  # noqa: E731


def wall_ms(fn, n):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


def first_calls(fn, k=3):
    ts = []
    for _ in range(k):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return o, ts


def perturbed(data, sigma, radius=6.0):
    from dynamis_state import radius_graph_pbc_cuda
    gen = torch.Generator(device="cpu").manual_seed(3)
    d2 = data.clone()
    d2.pos = data.pos + sigma * torch.randn(data.pos.shape, generator=gen).to(data.pos.device)
    n = d2.pos.shape[0]
    with torch.no_grad():
        ei2, off2, _ = radius_graph_pbc_cuda(data=type("Data", (object,), {
            "pos": d2.pos, "cell": data.cell, "natoms": [n], "pbc": data.pbc})(), radius=radius,
            max_num_neighbors_threshold=0, enforce_max_neighbors_strictly=False)
    d2.edge_index, d2.cell_offsets = ei2, off2
    d2.nedges = torch.tensor([ei2.shape[1]], dtype=torch.long, device=ei2.device)
    return d2


def list_syncs(fn):
    seen = {}
    orig = warnings.showwarning

    def show(msg, cat, fname, lineno, file=None, line=None):
        st = "".join(traceback.format_stack(limit=12)[:-2])
        seen.setdefault(st, 0)
        seen[st] += 1
    warnings.showwarning = show
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = show
            fn()
    finally:
        torch.cuda.set_sync_debug_mode(0)
        warnings.showwarning = orig
    print(f"==== {sum(seen.values())} synchronizing CUDA calls in one call, {len(seen)} sites")
    for st, c in seen.items():
        print(f"---- x{c}\n{st}")


def cpu_profile(fn, tag, rows=40):
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    print(f"===== CPU profile {tag} (sorted by self CPU)")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=rows))
    print(f"===== CPU profile {tag} (sorted by total CPU)")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=rows))
    prof.export_chrome_trace(f"logs/host_prof_{tag}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--fairchem", action="store_true", help="also time fairchem compiled (reference)")
    ap.add_argument("--prof", action="store_true", help="torch profiler CPU tables of the ungraphed fused predict")
    ap.add_argument("--syncs", action="store_true", help="list host syncs of one ungraphed predict")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--grow", action="store_true", help="also test a larger neighbour list (E > E_cap -> re-capture)")
    ap.add_argument("--deterministic", action="store_true",
                    help="torch.use_deterministic_algorithms(True) (inductor: no atomic scatter) -> bitwise checks")
    ap.add_argument("--prof-capture", action="store_true", help="cProfile the re-capture after --perturb")
    ap.add_argument("--no-tf32", action="store_true", help="FP32 mode (fairchem tf32=False)")
    args = ap.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    tf32 = not args.no_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    if args.fairchem:
        pred0, data = E.load(args.system, True, tf32)
        t0 = wall_ms(lambda: pred0.predict(data.clone()), args.iters)
        f00 = pred0.predict(data.clone())["forces"].detach().clone()
        print(f"fairchem compiled tf32={tf32}: {t0:.2f} ms / predict")
        del pred0
    pred, data = E.load(args.system, True, tf32)
    print(f"{args.system}: N={data.pos.shape[0]} E={data.edge_index.shape[1]}  rad_fold={E.RAD_FOLD}")
    E.patch(pred, use_op=True, path="v3", cuda_graph="cap")
    set_topology_epoch(0)
    t_ = time.time()
    pred.predict(data.clone())
    torch.cuda.synchronize()
    print(f"first fused predict {time.time() - t_:.1f} s")

    SEED = os.environ.get("SEED") == "1"   # reseed before every call (no effect on uma-s-1p2: quaternion wigner, no RNG;
    # the run-to-run noise is fairchem/inductor's atomic scatter -> use --deterministic for bitwise checks)

    def run_eager(d=data):
        if SEED:
            torch.manual_seed(0)
        o = pred.predict(d.clone())
        return o["energy"], o["forces"]

    te = wall_ms(run_eager, args.iters)
    _, f1 = [x.detach().clone() for x in run_eager()]
    e1, f1b = [x.detach().clone() for x in run_eager()]
    print(f"fused ungraphed (cap+epoch): {te:.2f} ms / predict  E={e1.item():.6f}  run-to-run forces rel "
          f"{rel(f1b, f1):.2e} bitwise {torch.equal(f1, f1b)}")
    if args.fairchem:
        print(f"fused vs fairchem forces rel {rel(f1, f00):.2e}")
    if args.syncs:
        list_syncs(run_eager)
    if args.prof:
        cpu_profile(run_eager, f"eager_{args.system}")
    if args.no_graph:
        return

    gp = GraphedPredict(pred, fast_recapture=os.environ.get("GP_FAST", "1") == "1",
                        pad=float(os.environ["GP_PAD"]) if os.environ.get("GP_PAD") else None)
    print(f"GraphedPredict pad={gp.pad}")
    t_ = time.perf_counter()
    o = gp(data.clone())
    torch.cuda.synchronize()
    print(f"graph capture (first): {(time.perf_counter() - t_) * 1e3:.1f} ms  {gp.timings}")

    def run_graph(d=data):
        if SEED:
            torch.manual_seed(0)
        o = gp(d.clone())
        return o["energy"], o["forces"]
    tg = wall_ms(run_graph, args.iters)
    eg, fg = [x.detach().clone() for x in run_graph()]
    _, fg2 = [x.detach().clone() for x in run_graph()]
    print(f"fused GRAPHED: {tg:.2f} ms / predict  E={eg.item():.6f}  (ungraphed {te:.2f}, x{te / tg:.2f})")
    print(f"graphed vs ungraphed: forces rel {rel(fg, f1):.2e} max abs {(fg - f1).abs().max().item():.2e} "
          f"bitwise {torch.equal(fg, f1)}; energy diff {abs(eg.item() - e1.item()):.3e} eV; graphed run-to-run "
          f"rel {rel(fg2, fg):.2e} bitwise {torch.equal(fg, fg2)}  captures {gp.ncapture}")
    if gp.pad is not None:   # same padded input through the ungraphed path (isolates graph vs no graph)
        from dynamis_model.nnp.uma_fused.graphed_predict import _with_edges, pad_edges
        dpad = _with_edges(data, pad_edges(data.edge_index, data.cell_offsets, data.pos.shape[0], gp.E_cap))
        set_topology_epoch(100)
        ep_, fp_ = [x.detach().clone() for x in run_eager(dpad)]
        set_topology_epoch(0)
        gp._pad_ep = None    # force the graph's padded topology to be rebuilt
        eg2, fg3 = [x.detach().clone() for x in run_graph()]
        print(f"graphed(padded) vs ungraphed(same padded input): forces rel {rel(fg3, fp_):.2e} bitwise "
              f"{torch.equal(fg3, fp_)}; energy diff {abs(eg2.item() - ep_.item()):.3e}; ungraphed padded vs "
              f"unpadded: forces rel {rel(fp_, f1):.2e} energy diff {abs(ep_.item() - e1.item()):.3e} eV")
    tg_nc = wall_ms(lambda: gp(data), args.iters)
    print(f"fused GRAPHED, caller passes data without .clone() (MD driver): {tg_nc:.2f} ms / predict")
    # host enqueue time of a replay (no sync)
    torch.cuda.synchronize()
    t_ = time.perf_counter()
    gp(data.clone())
    th = (time.perf_counter() - t_) * 1e3
    torch.cuda.synchronize()
    print(f"graphed call host time (incl. data.clone): {th:.3f} ms")
    if args.prof:
        cpu_profile(run_graph, f"graph_{args.system}", rows=15)

    if args.perturb > 0:
        d2 = perturbed(data, args.perturb)
        print(f"perturbed (sigma {args.perturb} A): E {data.edge_index.shape[1]} -> {d2.edge_index.shape[1]}")
        set_topology_epoch(1)
        (_, fe), ts = first_calls(lambda: run_eager(d2))
        fe = fe.detach().clone()
        tse = wall_ms(lambda: run_eager(d2), args.iters)
        print(f"ungraphed: calls after the nbr-list change {', '.join(f'{t:.1f}' for t in ts)} ms; steady {tse:.2f}")
        set_topology_epoch(2)
        if args.prof_capture:
            import cProfile
            import pstats
            pr = cProfile.Profile()
            pr.enable()
            run_graph(d2)
            torch.cuda.synchronize()
            pr.disable()
            print(f"==== cProfile of the re-capture call {gp.timings}")
            pstats.Stats(pr).sort_stats("tottime").print_stats(30)
            pstats.Stats(pr).sort_stats("cumtime").print_stats(30)
            set_topology_epoch(4)
        (_, fgp), ts = first_calls(lambda: run_graph(d2))
        fgp = fgp.detach().clone()
        tsg = wall_ms(lambda: run_graph(d2), args.iters)
        print(f"graphed: calls after the nbr-list change {', '.join(f'{t:.1f}' for t in ts)} ms; steady {tsg:.2f}; "
              f"captures {gp.ncapture}  recapture {gp.timings}")
        print(f"perturbed graphed vs ungraphed forces rel {rel(fgp, fe):.2e}  max abs {(fgp - fe).abs().max().item():.2e}"
              f" bitwise {torch.equal(fgp, fe)}")
        set_topology_epoch(3)
        fe2 = run_eager(d2)[1].detach().clone()
        print(f"perturbed ungraphed run-to-run forces rel {rel(fe2, fe):.2e}  max abs {(fe2 - fe).abs().max().item():.2e}"
              f" bitwise {torch.equal(fe2, fe)}")
    if args.grow:   # neighbour list built with a larger radius (extra edges beyond the 6 A cutoff contribute 0): E grows
        d3 = perturbed(data, args.perturb or 0.01, radius=6.0 * 1.03)
        print(f"grown list: E {data.edge_index.shape[1]} -> {d3.edge_index.shape[1]} (E_cap {gp.E_cap})")
        set_topology_epoch(10)
        (_, fe3), ts = first_calls(lambda: run_eager(d3))
        fe3 = fe3.detach().clone()
        print(f"ungraphed: calls after growth {', '.join(f'{t:.1f}' for t in ts)} ms")
        set_topology_epoch(11)
        (_, fg3), ts = first_calls(lambda: run_graph(d3))
        print(f"graphed: calls after growth {', '.join(f'{t:.1f}' for t in ts)} ms; captures {gp.ncapture} E_cap {gp.E_cap} "
              f"{gp.timings}; forces vs ungraphed rel {rel(fg3, fe3):.2e} max abs {(fg3 - fe3).abs().max().item():.2e}")
    print(f"peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
