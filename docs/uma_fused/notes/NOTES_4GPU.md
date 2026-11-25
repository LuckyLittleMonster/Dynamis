# NOTES_4GPU — first 3- and 4-GPU runs of the fused path (job 237536, 2026-11-25 04:45-05:10 UTC)

All runs: integ worktree, `source wt_env_m.sh`, `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq`
(`ch4_<k>k_mixed.xyz`), all library defaults (FP16 non-edge GEMMs + Triton exact Wigner, padded halo exchanger,
N headroom 1.5 for W>1, sfc_morton edge-weighted, turbo settings). No library file edited.
Logs/scripts: `logs/4gpu/` (runs.log = timestamps, chain*.sh = exact commands, *.npz = force dumps).
Commands (dist_bench): `torchrun --nproc_per_node=W benchmarks/uma_fused/dist_bench.py --system ch4_16k_mixed
[--fused --graph --exchanger default] --clean-exit --dump logs/4gpu/<tag>.npz`; compare with `--compare a.npz b.npz`.

## TL;DR
* **W=3 and W=4 fused whole-call-graph runs work: no crash, no hang, clean exit**, MD with repartitioning too.
* Correctness 16k: fused W=4 vs fused W=1 forces 7.2e-4 rel (energy +0.024 eV); W=2 7.3e-4, W=3 7.1e-4. This equals
  the fused W=1 run-to-run difference (two separate W=1 processes: 6.3e-4, 0.002 eV) -> partitioning adds nothing.
  Stock: W=4 vs W=1 8.4e-4 (0.02 eV). Fused vs stock (any W): 1.48-1.50e-3 forces, **energy +1.21 eV** (fused higher).
  The +1.2 eV offset is the FP16 default: `FP16_PARTS=off` fused W=1 vs stock W=1 = 1.07e-3 / +0.09 eV, and
  FP16-on vs FP16-off fused 1.43e-3 / +1.11 eV. (7e-8 rel of |E| = 1.65e7 eV; ~7.5e-5 eV/atom; at 64k W=4 offset is
  +5.0 eV = 4x, i.e. extensive.) Not checked against an FP32 reference on the mixed data (fp16ref/*.pt are for
  splited data) -> open question whether FP16 or TF32 is closer in energy.
* Perf 16k (ms per model call, median, all ranks within 0.05 ms):

| 16k atoms | W=1 | W=2 | W=3 | W=4 | 64k W=4 (16k/GPU) |
|---|---|---|---|---|---|
| stock (TF32 compiled) | 118.35 | 70.73 | 55.75-56.00 | 49.13 | 132.80 |
| fused graph | 53.19-53.39 | 33.82 | 27.64 | **22.53** | **61.15** |
| fused speed-up vs stock | 2.22x | 2.09x | 2.02x | 2.18x | 2.17x |
| fused strong-scaling eff. vs W=1 | 1 | 79 % | 64 % | 59 % | weak scaling 87 % |
| stock strong-scaling eff. | 1 | 84 % | 71 % | 60 % | weak 89 % |

* 4-GPU NVE 16k (fused-graph, dt 0.5 fs): 400 steps no rebalance: 1 capture/rank, step median 23.19 ms, mean (steps 1+)
  25.47 ms, Etot drift -0.13 eV, slope +0.10 eV/1000 st, std 0.059 eV, no slow step. 1000 steps rebalance 250:
  2 captures/rank (re-capture at step 500: 123 ms, no realloc), step median 23.54, mean 25.83 ms, drift -0.0013 eV,
  slope +0.020 eV/1000 st, std 0.060, max-min 0.32 eV; only slow steps = 250/500/750 (repartition, max 180 ms).
  Stock 4-GPU 400 steps: median 61.22 / mean 64.81 ms, drift -0.03 eV, std 0.056 -> fused MD step 2.64x faster.

## Details
### Per-rank geometry (16k, sfc_morton)
| W | N_local | N_ghost (fused padded / stock) | E per rank (fused local-target / stock incl. ghost targets) |
|---|---|---|---|
| 1 | 16002 | 0 | 557738 |
| 2 | 8001 | 3038-3095 / 2324-2368 | 276-282k / 341-349k |
| 3 | 5334 | 3858, **5600** (middle slab, 2 neighbours), 3880 / 2959-4282 | 182-191k / 273-304k |
| 4 | 4000-4001 | 3322-3555 / 2518-2556 | 138-143k / 207-212k |
| 64k W=4 | 16002 | 8015 / 6128 | 560.7k / 728.7k |
Fused ghost counts are larger (padded halo capacity + 0.5 A ghost buffer), but the fused path only evaluates
local-target edges (stock evaluates ~1.5x more edges at W=4). Strong-scaling loss at W=4 16k: E per rank is
1/4 of W=1 (138k vs 558k) yet time is 22.5 vs 53.3 ms -> ~fixed per-call overhead + node work on 7.4k nodes.
64k W=4 per rank (E 560.7k ~ W=1 16k E 557.7k, N 24k nodes) = 61.15 vs 53.3 ms: +7.9 ms for ghosts + halo exchange.

### Force/energy comparisons (`--compare`, forces rel = ||dF|| / ||F_ref||)
| a vs b | forces rel | max abs eV/A | energy diff eV |
|---|---|---|---|
| fused W=4 vs fused W=1 | 7.24e-4 | 5.8e-3 | +0.024 |
| fused W=3 vs fused W=1 | 7.11e-4 | 6.4e-3 | -0.010 |
| fused W=2 vs fused W=1 | 7.25e-4 | 5.5e-3 | -0.004 |
| fused W=1 run 2 vs run 1 (separate processes) | 6.25e-4 | 4.3e-3 | -0.002 |
| stock W=4 / W=3 / W=2 vs stock W=1 | 8.43e-4 / 8.42e-4 / 8.49e-4 | 5.6e-3 / 5.1e-3 / 6.3e-3 | +0.020 / -0.022 / -0.048 |
| fused W=4 vs stock W=4 / W=1 | 1.495e-3 / 1.477e-3 | 1.2e-2 | +1.208 / +1.228 |
| fused W=1 FP16_PARTS=off vs stock W=1 | 1.07e-3 | 7.4e-3 | +0.090 |
| fused W=1 FP16_PARTS=off vs fused W=1 (FP16 default) | 1.43e-3 | 9.2e-3 | -1.113 |
Note: the fused W=1 path is NOT bitwise reproducible across processes (6.3e-4 rel between two identical runs);
probably edge order from the radius graph / non-fused scatter ops, not the fused kernels (not investigated).

### Timing caveats
W=1 fused (53.39), W=1 stock and W=2 fused ran concurrently on separate GPUs (host contention possible); the
re-run of fused W=1 alone gave 53.19 -> negligible. Fused W=1 here (UMAModel through Dynamis, 53.2 ms) is ~6 ms above
the canonical e2e harness 16k number (47.0 ms, splited data) -> Dynamis-side per-call overhead / mixed data
(E 557.7k vs 580k splited) not separated. First call (compile + capture): fused 46-126 s (126 s at W=4 cold), stock 31-89 s.

### MD logs
`logs/4gpu/md4_16k.log` (400 steps), `md4_16k_1k.log` (1000 steps, rebalance 250); first step incl. compile/capture
72-73 s, first rebuild_halo one-off 0.53-1.07 s; halo rebuild median 5.7-6.2 ms, initialize_buffers 1.7-2.3 ms.
Stock 4-GPU MD, same 400 steps no rebalance (`logs/4gpu/md4s_16k.log`): step median 61.22 ms, mean 64.81 ms, p99 75.3,
halo rebuild median 11.8 ms (initialize_buffers 7.3), Etot drift -0.031 eV, slope +0.12 eV/1000 st, std 0.056 eV.
=> fused 4-GPU MD step 2.64x faster (median 23.19 vs 61.22 ms), energy conservation equivalent (std 0.059 vs 0.056).

## Open questions / problems
1. Energy offset FP16 default vs TF32/stock: +1.2 eV at 16k (extensive). Check vs an FP32 reference on mixed data.
2. Fused W=1 not bitwise run-to-run (6e-4 rel) — find the non-deterministic op (radius graph order? index_add?).
3. Strong-scaling efficiency at W=4 16k only 59 % (both stock and fused): per-call fixed cost dominates at 4k
   atoms/GPU; W=3 middle rank has 1.45x the ghosts of the outer ranks (sfc_morton slabs) -> load imbalance on nodes.
