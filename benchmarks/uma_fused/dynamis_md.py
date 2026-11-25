"""Fused vs stock UMA-s through Dynamis' own UMAModel + Simulator (single GPU, W = 1). NOTES_INTEG_A.md.

    python benchmarks/uma_fused/dynamis_md.py --system ch4_2k_splited --compare --bench 20
    python benchmarks/uma_fused/dynamis_md.py --system ch4_2k_splited --md fused --steps 2000

--compare: stock and fused UMAModel (same TF32 compiled settings) on the same state: energy / forces diff.
--bench N: ms per predict (UMAModel.__call__ incl. halo-less exchange + radius graph) and per Verlet step.
--md stock|fused: NVE run through Simulator.step (velocity Verlet), logs E_tot drift / fluctuation, per-step
times, dynamo recompiles and the fused op's capacity re-allocations / topology updates.
"""
import argparse
import os
import socket
import sys
import time

import numpy as np
import torch

DATA = os.environ.get("DYNAMIS_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../experiments/exp_datasets/baselines"))


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def make_settings(compile_):
    from fairchem.core.units.mlip_unit import InferenceSettings
    # identical for stock and fused (fused_inference_settings would force the same)
    return InferenceSettings(tf32=True, merge_mole=True, compile=compile_, activation_checkpointing=False,
                             external_graph_gen=True)


def make_model(fused, compile_, graph=False):
    from dynamis_model.nnp import UMAModel
    return UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=make_settings(compile_),
                    fused=fused, fused_graph=graph)


def make_sim(model, system, dt, outdir):
    from ase.io import read
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_state import TorchDistEnv
    path = os.path.join(DATA, system + ".xyz")
    L = float(read(path).cell.array[0, 0])
    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1, init_method=f"tcp://127.0.0.1:{free_port()}") \
        if not torch.distributed.is_initialized() else TorchDistEnv(is_distributed=True)
    cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=dt, total_steps=0, side_length_angstrom=L, cutoff_angstrom=6.0,
                          rebalance_interval=0, traj_interval=0, log_interval=0, output_dir=outdir,
                          enable_drift_watchdog=False)
    sim = Simulator(model, Verlet(dt=dt), tde.dist_env, cfg, tde.device)
    sim.setup(path)
    set_velocities(sim.state._state, TEMP_K)
    return sim


TEMP_K = float(os.environ.get("MD_TEMP_K", "298"))


def set_velocities(state, T, seed=1234):
    """Maxwell-Boltzmann velocities at T (A/fs), zero net momentum. The CH4 xyz files carry ASE momenta
    (amu*A/ase_time); Dynamis' TrajectoryReader divides by the mass but not by ase.units.fs -> velocities 10.2x too
    large (Ekin ~36 keV at 2k) -> replaced here."""
    from dynamis_state import ATOMIC_MASSES as TORCH_MASSES
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2
    mi = state.local_molecular_info
    m = TORCH_MASSES.to(mi.atom_positions.device)[mi.atom_types.reshape(-1).long()].double()
    g = torch.Generator(device="cpu").manual_seed(seed)
    kT = 8.617333262e-5 * T * EV_PER_A_TO_AMU_A_PER_FS2
    v = torch.randn(m.shape[0], 3, generator=g, dtype=torch.float64).to(m.device) * (kT / m[:, None]).sqrt()
    v -= (m[:, None] * v).sum(0) / m.sum()
    mi.atom_velocities.copy_(v.to(mi.atom_velocities.dtype))


def kinetic_ev(state):
    from dynamis_state import ATOMIC_MASSES as TORCH_MASSES
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2
    mi = state.local_molecular_info
    m = TORCH_MASSES.to(mi.atom_positions.device)[mi.atom_types.reshape(-1).long()]
    return 0.5 * (m[:, None] * mi.atom_velocities.double() ** 2).sum() / EV_PER_A_TO_AMU_A_PER_FS2


def cap_stats():
    try:
        from dynamis_model.nnp.uma_fused.fused_block_v3 import _CAP
        cs = next(iter(_CAP.values()))
        return dict(gen=cs["gen"], upd=cs["upd"], E_cap=cs["E_cap"], N_cap=cs["N_cap"], tiles=cs["topo"].tile_cap)
    except (ImportError, StopIteration):
        return {}


def dynamo_frames():
    from torch._dynamo.utils import counters
    return sum(counters["frames"].values()) if "frames" in counters else 0, dict(counters["stats"])


def timed(fn, n, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return np.array(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--cprof", action="store_true")
    ap.add_argument("--trace", action="store_true", help="torch.profiler chrome traces of 3 calls per model")
    ap.add_argument("--md", choices=("stock", "fused", "fused-graph"))
    ap.add_argument("--graph", action="store_true", help="--compare/--bench: fused model with the whole-call graph")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--out", default=None, help="npz with the MD energies / step times")
    args = ap.parse_args()
    compile_ = not args.no_compile
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as U
    outdir = os.environ.get("TMPDIR", "/tmp") + "/dynamis_md_out"
    os.makedirs(outdir, exist_ok=True)

    if args.compare or args.bench:
        stock, fused = make_model(False, compile_), make_model(True, compile_, args.graph)
        sim = make_sim(stock, args.system, args.dt, outdir)
        st = sim.state._state
        fused.initialize_buffers(sim.state.local_partition_info, device="cuda")   # as Simulator does for its model
        N = st.local_molecular_info.num_atoms
        res = {}
        for name, m in (("stock", stock), ("fused", fused)):
            t0 = time.time()
            e, f = m(st)
            torch.cuda.synchronize()
            print(f"{name}: first call {time.time() - t0:.1f} s", flush=True)
            e, f = m(st)
            e2, f2 = m(st)
            res[name] = (e.double() / U, f.double() / U, e2.double() / U, f2.double() / U)
        es, fs, es2, fs2 = res["stock"]
        ef, ff, ef2, ff2 = res["fused"]
        rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
        print(f"{args.system}: N={N}  E stock {es.item():.6f} eV  fused {ef.item():.6f} eV  "
              f"diff {abs(ef - es).item():.3e} eV ({abs(ef - es).item() / abs(es.item()):.2e} rel, "
              f"{abs(ef - es).item() / N * 1e3:.3f} meV/atom); stock run-to-run {abs(es2 - es).item():.3e} eV")
        print(f"forces fused vs stock rel {rel(ff, fs):.2e}  max abs {(ff - fs).abs().max().item():.3e} eV/A  "
              f"|F| rms {fs.pow(2).mean().sqrt().item():.3f}; run-to-run stock {rel(fs2, fs):.2e} fused "
              f"{rel(ff2, ff):.2e}")
        if args.bench:
            for name, m in (("stock", stock), ("fused", fused)):
                t = timed(lambda: m(st), args.bench)
                print(f"{name}: UMAModel.__call__ {np.median(t):.2f} ms median (mean {t.mean():.2f}, "
                      f"min {t.min():.2f}, max {t.max():.2f}) over {args.bench}", flush=True)
            for name, m in (("stock", stock), ("fused", fused)):
                sim.model = m
                sim.integrator.reset()
                t = timed(lambda: sim.step(args.dt), args.bench)
                print(f"{name}: Simulator.step (Verlet, 1 predict) {np.median(t):.2f} ms median "
                      f"(mean {t.mean():.2f}, max {t.max():.2f})", flush=True)
            print(f"cap stats {cap_stats()}")
        if args.trace:
            from torch.profiler import ProfilerActivity, profile
            for name, m in (("stock", stock), ("fused", fused)):
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        m(st)
                    torch.cuda.synchronize()
                fn = f"logs/ia_trace_{name}{'_graph' if args.graph else ''}_{args.system}.json"
                prof.export_chrome_trace(fn)
                print(f"===== trace {name} (3 calls) -> {fn}")
                print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=14, max_name_column_width=60))
        if args.cprof:
            import cProfile
            import pstats
            for name, m in (("stock", stock), ("fused", fused)):
                pr = cProfile.Profile()
                torch.cuda.synchronize()
                pr.enable()
                for _ in range(5):
                    m(st)
                torch.cuda.synchronize()
                pr.disable()
                print(f"===== cProfile {name} (5 calls)")
                pstats.Stats(pr).sort_stats("tottime").print_stats(18)
        return

    if args.md:
        model = make_model(args.md != "stock", compile_, args.md == "fused-graph")
        sim = make_sim(model, args.system, args.dt, outdir)
        st = sim.state._state
        N = st.local_molecular_info.num_atoms
        rows, times = [], []
        t_first = time.time()
        fr0 = None
        for step in range(args.steps):
            t0 = time.perf_counter()
            epot, _ = sim.step(args.dt)
            if step % args.log_every == 0 or step == args.steps - 1:
                ep = epot.double().item() / U
                ek = kinetic_ev(st).item()
                rows.append((step, ep, ek, ep + ek))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
            if step == 0:
                print(f"first step (incl. compile / capture) {time.time() - t_first:.1f} s", flush=True)
            if step == 20:
                fr0 = dynamo_frames()
                cap0 = cap_stats()
            if step % 500 == 0:
                print(f"step {step}: Epot {rows[-1][1]:.4f} Ekin {rows[-1][2]:.4f} Etot {rows[-1][3]:.6f} eV  "
                      f"step {times[-1]:.2f} ms  cap {cap_stats()}", flush=True)
        r = np.array(rows)
        t = np.array(times)
        s, etot = r[:, 0], r[:, 3]
        slope = np.polyfit(s, etot, 1)[0]
        resid = etot - np.polyval(np.polyfit(s, etot, 1), s)
        T = 2 * r[:, 2] / (3 * N * 8.617333e-5)
        print(f"== NVE {args.md} {args.system} N={N} dt={args.dt} fs steps={args.steps}")
        print(f"Etot(0) {etot[0]:.6f} eV  Etot(end) {etot[-1]:.6f}  drift end-start {etot[-1] - etot[0]:.4e} eV "
              f"({(etot[-1] - etot[0]) / N * 1e3:.4f} meV/atom)  slope {slope * 1000:.4e} eV/1000 steps "
              f"({slope * 1000 / N * 1e3:.4f} meV/atom/1000 steps)")
        print(f"Etot fluctuation std {etot.std():.4e} eV (detrended {resid.std():.4e}), max-min {etot.max() - etot.min():.4e};"
              f"  Epot std {r[:, 1].std():.3f} eV  T mean {T.mean():.1f} K (start {T[0]:.1f}, end {T[-1]:.1f})")
        print(f"step time ms: median {np.median(t[20:]):.2f} mean {t[20:].mean():.2f} p99 {np.percentile(t[20:], 99):.2f} "
              f"max {t[20:].max():.2f} (steps 20+); first 5: {', '.join(f'{x:.0f}' for x in t[:5])}")
        print(f"dynamo frames/stats at step 20: {fr0}  at end: {dynamo_frames()}")
        print(f"fused cap stats at step 20: {cap0}  at end: {cap_stats()}  (gen = capacity re-allocations -> "
              f"recompile/recapture; upd = topology re-packs)")
        gp = getattr(model, "_graphed", None)
        if gp is not None:
            print(f"whole-call graph: captures {gp.ncapture}, E_cap {gp.E_cap}, last re-capture timings "
                  f"{getattr(gp, 'timings', None)}")
        slow = np.nonzero(t[20:] > 2 * np.median(t[20:]))[0] + 20
        print(f"steps slower than 2x median: {len(slow)} at {slow[:20].tolist()}")
        if args.out:
            np.savez(args.out, rows=r, times=t)


if __name__ == "__main__":
    main()
