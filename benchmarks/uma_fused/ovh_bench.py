"""Per-call overhead of Dynamis' fused UMAModel (fused=True, fused_graph=True), W = 1. NOTES_OVH.md.

    python benchmarks/uma_fused/ovh_bench.py --system ch4_16k_mixed --bench 30 [--sections] [--trace tag] [--dump f.pt]

--bench N   : UMAModel.__call__ ms (median of N, synchronised per call, same as dynamis_md.py --bench)
--sections  : host-time breakdown per stage (wrappers, no extra syncs) and, second pass, the same with a
              torch.cuda.synchronize() before/after every stage (= GPU+host cost of the stage, serialised)
--trace tag : torch.profiler chrome trace of 3 calls -> logs/ovh/trace_<tag>.json + GPU busy / wall
--dump f.pt : energy / forces of one call (for force comparisons between code versions)
--md N      : N Verlet NVE steps through Simulator.step (dt --dt), Etot drift / std, step ms
"""
import argparse
import collections
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import dynamis_md as DM  # noqa: E402

SYNC = [False]
WR = [False]
ACC = collections.defaultdict(list)


def wrap(owner, name, label):
    fn = getattr(owner, name)

    def w(*a, **k):
        if SYNC[0]:
            torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn(*a, **k)
        if SYNC[0]:
            torch.cuda.synchronize()
        ACC[label].append((time.perf_counter() - t) * 1e3)
        return r
    w._orig = fn
    setattr(owner, name, w)


def install_wrappers(model):
    import dynamis_model.nnp.uma as U
    import dynamis_model.nnp.uma_fused.graphed_predict as GP
    import dynamis_model.nnp.uma_fused.dynamis_fused as DF
    wrap(U, "radius_graph_pbc_cuda", "radius_graph")
    wrap(U.AtomicData, "__init__", "AtomicData()")
    wrap(U.FeaturePushToExchange, "apply", "FeaturePush.apply")
    wrap(GP, "pad_edges", "pad_edges")
    wrap(GP, "_update_topology", "_update_topology")
    wrap(DF, "new_topology", "new_topology")
    g = model._graphed
    wrap(type(g), "__call__", "GraphedPredict.__call__")
    wrap(torch.cuda.CUDAGraph, "replay", "graph.replay")
    wrap(torch.Tensor, "backward", "dummy backward")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_16k_mixed")
    ap.add_argument("--bench", type=int, default=30)
    ap.add_argument("--sections", action="store_true")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--md", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--cmp-skin", type=float, default=0.0,
                    help="same process, same state: forces exact list (skin off) vs skin list S A, + run-to-run")
    ap.add_argument("--cmp-old", action="store_true",
                    help="same process/state: forces with every ovh change off (skin, W1 shortcut, fast AtomicData, "
                         "chunked packer) vs the current env settings")
    ap.add_argument("--perturb", type=float, default=0.0, help="displace atoms by N(0, sigma) before everything")
    args = ap.parse_args()
    outdir = os.environ.get("TMPDIR", "/tmp") + "/dynamis_md_out"
    os.makedirs(outdir, exist_ok=True)
    model = DM.make_model(True, True, True)
    sim = DM.make_sim(model, args.system, args.dt, outdir)
    st = sim.state._state
    if args.perturb:
        g = torch.Generator(device="cpu").manual_seed(3)
        p = st.local_molecular_info.atom_positions
        p.add_((args.perturb * torch.randn(p.shape, generator=g, dtype=torch.float64)).to(p.dtype).to(p.device))
    N = st.local_molecular_info.num_atoms
    t0 = time.time()
    e, f = model(st)
    torch.cuda.synchronize()
    print(f"{args.system}: N={N} first call {time.time() - t0:.1f} s", flush=True)
    for _ in range(3):
        e, f = model(st)
    gp = model._graphed
    import dynamis_model.nnp.uma as U
    pos = st.local_molecular_info.atom_positions
    sc = st.sim_config
    ei, _, _ = U.radius_graph_pbc_cuda(data=type("D", (object,), {"pos": pos, "cell": sc.cell.unsqueeze(0),
                                       "natoms": [N], "pbc": sc.pbc.unsqueeze(0)})(), radius=sc.cutoff,
                                       max_num_neighbors_threshold=0, enforce_max_neighbors_strictly=False)
    print(f"E = {ei.shape[1]}  E_cap {gp.E_cap}  captures {gp.ncapture}  cap {DM.cap_stats()}", flush=True)
    if args.dump:
        e, f = model(st)  # noqa
        torch.save(dict(energy=e.detach().double().cpu(), forces=f.detach().double().cpu()), args.dump)
        print(f"dumped {args.dump}")
    def measure(tag):
        if args.bench:
            for rep in range(2):
                t = DM.timed(lambda: model(st), args.bench)
                print(f"UMAModel.__call__ {np.median(t):.2f} ms median (mean {t.mean():.2f}, min {t.min():.2f}, "
                      f"max {t.max():.2f}) over {args.bench}", flush=True)
            # replay alone (graph only, same inputs): GPU time of the captured part
            torch.cuda.synchronize()
            t = DM.timed(lambda: gp.graph.replay(), args.bench)
            print(f"graph.replay alone {np.median(t):.2f} ms median", flush=True)
        if args.sections:
            if not WR[0]:
                install_wrappers(model)
                WR[0] = True
            for sync in (False, True):
                SYNC[0] = sync
                ACC.clear()
                n = 10
                torch.cuda.synchronize()
                ts = []
                for _ in range(n):
                    t = time.perf_counter()
                    model(st)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t) * 1e3)
                print(f"== sections ({'sync around each' if sync else 'host time, no extra sync'}), call median "
                      f"{np.median(ts):.2f} ms")
                for k, v in ACC.items():
                    print(f"   {k:28s} {np.median(v) * len(v) / n:8.3f} ms/call  ({len(v) / n:.0f} x)")
            SYNC[0] = False
        if args.trace:
            from torch.profiler import ProfilerActivity, profile
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    model(st)
                torch.cuda.synchronize()
            fn = f"logs/ovh/trace_{args.trace}{tag}.json"
            prof.export_chrome_trace(fn)
            print(f"trace -> {fn}")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=70))
    if args.cmp_old:
        import dynamis_model.nnp.uma_fused.gpu_pack as GPK
        rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()  # noqa: E731
        keys = ("DYNAMIS_UMA_SKIN", "DYNAMIS_W1_SHORTCUT", "DYNAMIS_FAST_ATOMICDATA")
        saved, chunk = {k: os.environ.get(k) for k in keys}, GPK.PACK_CHUNK
        os.environ.update(DYNAMIS_UMA_SKIN="0", DYNAMIS_W1_SHORTCUT="0", DYNAMIS_FAST_ATOMICDATA="0")
        GPK.PACK_CHUNK = 0
        o = [tuple(x.clone() for x in model(st)) for _ in range(2)]
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        GPK.PACK_CHUNK = chunk
        nw = [tuple(x.clone() for x in model(st)) for _ in range(2)]
        print(f"cmp-old: forces new vs old rel {rel(nw[0][1], o[0][1]):.3e}, energy diff "
              f"{(nw[0][0] - o[0][0]).item():.4e} (internal units); run-to-run old {rel(o[1][1], o[0][1]):.3e} new "
              f"{rel(nw[1][1], nw[0][1]):.3e}; captures {gp.ncapture}", flush=True)
    print('==== measure: skin', os.environ.get('DYNAMIS_UMA_SKIN', '0'), flush=True)
    measure('')
    if args.cmp_skin:
        rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()  # noqa: E731
        os.environ["DYNAMIS_UMA_SKIN"] = "0"
        r = [model(st) for _ in range(2)]
        r = [(e.clone(), f.clone()) for e, f in r]
        os.environ["DYNAMIS_UMA_SKIN"] = str(args.cmp_skin)
        q = [model(st) for _ in range(2)]
        q = [(e.clone(), f.clone()) for e, f in q]
        print(f"cmp-skin {args.cmp_skin}: forces skin vs exact rel {rel(q[0][1], r[0][1]):.3e} (max abs "
              f"{(q[0][1] - r[0][1]).abs().max().item():.3e}), energy diff {(q[0][0] - r[0][0]).item():.4e}; "
              f"run-to-run exact {rel(r[1][1], r[0][1]):.3e}, skin {rel(q[1][1], q[0][1]):.3e}; bitwise skin==exact "
              f"{torch.equal(q[0][1], r[0][1])}; captures {gp.ncapture} E_cap {gp.E_cap} stats "
              f"{model._skin_nl.stats}", flush=True)
        print('==== measure: skin', args.cmp_skin, flush=True)
        measure('_skin')
    if args.md:
        from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as Uc
        rows, times = [], []
        sim.integrator.reset()
        for step in range(args.md):
            t0 = time.perf_counter()
            epot, _ = sim.step(args.dt)
            if step % 10 == 0 or step == args.md - 1:
                ep = epot.double().item() / Uc
                ek = DM.kinetic_ev(st).item()
                rows.append((step, ep, ek, ep + ek))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        r, t = np.array(rows), np.array(times)
        s, et = r[:, 0], r[:, 3]
        sl = np.polyfit(s, et, 1)
        res = et - np.polyval(sl, s)
        print(f"== NVE {args.system} {args.md} steps dt {args.dt}: Etot drift {et[-1] - et[0]:+.4f} eV, slope "
              f"{sl[0] * 1000:+.4f} eV/1000 st, detrended std {res.std():.4f}, max-min {et.max() - et.min():.4f}; "
              f"step ms median {np.median(t[5:]):.2f} mean {t[5:].mean():.2f} max {t[5:].max():.2f}; captures "
              f"{gp.ncapture}; cap {DM.cap_stats()}")
        extra = getattr(getattr(model, "_skin_nl", None), "stats", None)
        if extra:
            print(f"neighbour-list stats {extra}")
        os.makedirs("logs/ovh", exist_ok=True); np.savez(f"logs/ovh/md_{args.system}_{os.environ.get('DYNAMIS_UMA_SKIN', '0')}.npz", rows=r, times=t)


if __name__ == "__main__":
    main()
