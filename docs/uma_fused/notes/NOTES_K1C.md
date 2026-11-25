# NOTES_K1C — CuTe paired-CTA K1 (conv1 GEMMs + bias/sigmoid + ilv epilogue). Worktree k1c, GPU 3
Started 21:42 UTC 2026-11-24 (job 237402 ends 23:40, stop runs ~23:25). No commits. `source wt_env.sh`; timing under
`flock /mnt/home/hqin1/data/uma_fused/gpu3.lock`.

## Files
* Scripts: `run_k1c_e2e.sh <system> <tag>` (canonical e2e A/B/A/B triton vs cute, under gpu3.lock),
  `run_k1c_lib.sh` (library test both K1s + 2k e2e), `run_k1c_final.sh` (2k L0-3 + 16k max-edges + library + e2e 16k/2k);
  logs in `logs/k1c_*.log`.
* Kernel versions: `k1_cute.py` (current = v2 tuned), `k1_cute_v2_best_1p147.py` (copy), `k1_cute_v1_best_1p70.py`
  (v1: N=256, P0 N=512 / m1 N=512 dedup, no acc double buffer), `k1_cute_v3.py` (slot ring, rejected).
* `dynamis_model/src/dynamis_model/nnp/uma_fused/k1_cute.py` — K1 drop-in (same interface as k1_conv1.K1:
  `K1(W0, W1, W2, b0)`, `k1(A, save_z, save_g, cnt=None)`). Env knobs (defaults best): K1C_AST 8 / K1C_WST 4 (ring
  stages), K1C_EPI_WG 4 (1|2|4 epilogue warpgroups), K1C_SUBW 16, K1C_NCL (clusters, default 76 = best; 74 1.159,
  72 1.175), K1C_A0POL 2, K1C_ORDER 0 (pass order), K1C_SPLIT_TMA 0, K1C_PROBE (1 no epilogue work, 2 A from one pair
  tile (L2), 4 no MMAs, 16 no TMA (MMA on stale stage 0), 32 one acc handoff per pair; combine bits).
* `k1_cute_tl.py` (k1_cute + clock64 MMA-warp wait timers into a debug tensor) + `benchmarks/uma_fused/tl_k1c.py`.
* sweep_k1c.py env: `BURST=5` (unthrottled burst timing, use this), `ENERGY=1` (NVML energy per call, sustained),
  `MOD=<module>` inside a SWEEP entry selects another kernel file; default A = real K0 output (16k L2), `--synthetic`.
* `benchmarks/uma_fused/test_k1c.py --capture $UMA_CAP16K --layer 2 --nt 4842 [--cnt N] [--no-time]` — synthetic A (randn*0.5),
  real weights; compares save_z / save_g vs Triton K1 per column block, repro, timing.
* `benchmarks/uma_fused/sweep_k1c.py` — in-process A/B of env configs: `SWEEP='K1C_PROBE=1;K1C_EPI_WG=2' python ... --capture ..`
  (module reloaded per config; compiled kernel held per K1 instance — an earlier version cached in a module dict and
  silently ran the LAST config for all entries: numbers before 22:05 from sweeps are invalid).

## STATUS (final for session 1, 22:55 UTC)
* Current best = `k1_cute.py` (v2 + A cache hints on last use (A0POL 2) + 4 epilogue warpgroups, AST 8 / WST 4,
  one TMA warp); copy `k1_cute_v2_best_1p147.py`. Library switch `DYNAMIS_UMA_K1=cute` (fused_block_v3.py; default
  triton). Interface unchanged (cnt / device counts ok, CUDA-graph cap mode ok).
* K1 alone, B4 harness (`K1_MOD=dynamis_model.nnp.uma_fused.k1_cute TILE_LOCAL=1 test_block_fwd_b4.py`):
  **16k 1.122 ms vs Triton 1.254 (-10.5 %); 2k 0.175 vs 0.206 (-15 %)**. Burst sweep 16k: 1.147 vs 1.280.
  Target 0.8 NOT reached (bounds below). B4 totals hardly move (16k 4.009 vs 4.026, 2k 0.651 vs 0.658: K2 measured
  slower right after the CuTe K1 -- power state, see below).
* Canonical e2e (run_k1c_e2e.sh, triton/cute/triton/cute, current default, logs/k1c_final.log):
  **16k triton 49.88 / 49.93 vs cute 49.25 / 49.35 ms (-0.6 ms, -1.2 %)**; **2k triton 9.23 / 9.26 vs cute 9.15 / 9.15 (-0.1 ms)**
  Earlier run (logs/k1c_e2e_16k_c.log): 16k 50.01 / 49.96 vs 49.38 / 49.24. EPI_WG 2 version:
  16k 49.92 / 49.97 vs 49.83 / 49.72, 2k 9.21 / 9.23 vs 9.18 / 9.20.
  Final verification of the default (logs/k1c_final.log): 2k L0-3 + 16k max-edges + library all as below, repro.
* Correct: zp / g bitwise == Triton K1 except m1 / m2 columns (SO(2) dedup changes fp32 accumulation order: rel
  1.7e-5 / 1.3e-5, ~0.4 % of FP16 values 1 ulp) and g (exp sigmoid, rel 2.4e-6). Node messages vs fp64 IDENTICAL to
  Triton K1 to 3 digits: 2k L0-3 3.07e-4 / 4.39e-4 / 5.29e-4 / 2.54e-4, 16k L2 --max-edges 200000 5.16e-4. Bitwise
  reproducible. Library (`DYNAMIS_UMA_K1=cute test_autograd_v3.py --capture 2k --layer 1 --op`): out 4.39e-4, dx
  6.80e-4, dwigner 6.16e-4, dwigner_inv 1.05e-3, dradial 8.18e-4 = unchanged, repro, op == apply.
* **K1 runs at the GPU POWER CAP in sustained loops.** Sustained K1 loops draw ~1150-1200 W (cap 1200 W), SM clock
  drops to 1.0-1.4 GHz (nvidia-smi sampling); energy per K1 call ~1.9 J for BOTH Triton and CuTe (NVML energy
  counter, `ENERGY=1 sweep_k1c.py`): sustained both ~1.63 ms/call. Synthetic randn A burns even more. Energy split
  (CuTe v2 probes, sustained): MMA only 0.93 J, TMA + epilogue w/o MMA 1.15 J, epilogue alone 0.35 J, full 1.90 J.
  => timing in this file after 22:15 uses `BURST=5` (5-call bursts after 60 ms idle, median of 8); earlier
  sustained-loop numbers are power-capped. Coordinator: the e2e may be (partly) power-capped as well, which would
  explain why kernel-level gains shrink in e2e.
* Bounds of the current kernel (burst, 16k): MMA only (probe 17) 0.67 (raw 2-CTA MMA rate floor 0.60), TMA only (5)
  0.49, epilogue only (20, 4 WG) 0.33, TMA + epilogue (4) 0.80, TMA + MMA (1) 0.91, full 1.147. TMA + MMA do not
  overlap (0.91 vs max 0.67); not fixed by: deeper rings, split A / W TMA warps, fewer A loads (v3), N=256 MMAs (v1).

## Measurement caveat
Sustained loops are power-capped (see STATUS): Triton K1 1.29-1.66 ms at 16k depending on how long the loop ran and
on the data (synthetic randn A worst). Use `BURST=5 sweep_k1c.py` (real A, interleaved configs): run-to-run spread
< 0.5 %. Triton K1 = 1.278-1.281 ms there.

## v1 (k1_cute.py first version, 21:45-22:05)
Cluster (2,1,1), cta_group::2 M=256 N=256 SS MMAs, CTA v owns 128-tile 2*pair+v; A by 2-CTA TMA (evict-first; P0 no
hint so P1 re-reads A_m0 from L2), W from host-arranged Wflat [60*256, 64] (consumption order) by 2-CTA TMA (evict-last).
Passes: P0 gate|z0a (N=512 = 2 regions), P1 z0b+pad (N=256), P2 m1 SO(2) dedup (re|im both live, NEGATE_B), P3 m2.
192 threads: warps 0-3 epilogue, 4 MMA, 5 TMA. 4 A x 16 KB + 6 W x 16 KB stages.
* Correct first try: z0a / z0b / m2 / gate pre-sigmoid BITWISE equal to Triton K1; m1 rel 1.7e-5 (dedup changes fp32
  accumulation order; 0.4 % of FP16 values differ by 1 ulp); g rel 2.4e-6 (exp sigmoid). Bitwise reproducible.
  Odd tile count + device cnt < nt OK (rows beyond cnt untouched).
* 16k in-process (sweep, Triton 1.57-1.60 in the same process):
  | config | ms |
  |---|---|
  | full | 1.70 |
  | EPI_WG=2 | 1.50 |
  | AST 6 / WST 6 | 1.68 |
  | probe 1 (no epilogue work) | 1.18 |
  | probe 3 (+ A from L2) | 1.21 -> A HBM read is NOT the bound |
  | probe 5 (no epilogue, no MMA: TMA only) | 0.55 |
  | probe 7 | 0.47 |
  => (1) the MMA path is ~2x the tensor roofline (0.68 ms incl. z0b pad): every pass (N=512) uses all of TMEM, so
  the next pass waits for the previous commit -> tensor pipe drains 4x per pair tile, + W ring only ~1.5 us ahead;
  (2) the epilogue is not overlapped (+0.5 ms).
* Plan v2: 6 single-region passes alternating TMEM regions 0/1 (acc double-buffered): gate, z0a, z0b (N=128 MMAs,
  two k-steps per W stage), m1 half 0 / half 1 (SO(2) dedup with N=128 MMAs: re 128 + im 128 cols per region,
  W stage rows [Wa[h0:h0+64], Wb[..], Wa[h0+64:h0+128], Wb[..]] so each CTA's 2-CTA half is [Wa 64 rows; Wb 64 rows]),
  m2 (dedup the same way, 4 W stages). A_m0 read 3x / A_m1 2x (L2), W stages 50 / pair (was 60).

## v2 (22:00, current k1_cute.py; v1 kept as k1_cute_v1_best_1p70.py)
All MMAs cta_group::2 M=256 N=128; W stage = two 128-row N=128 B tiles (Wflat [100*128, 64]); 6 single-region passes
alternating TMEM regions 0 / 1 (acc double-buffered): gate, z0a, z0b (no padding), m1 half 0, m1 half 1 (SO(2) dedup
per half: re 128 | im 128 cols), m2 (dedup). A loads 76 / pair (A_m0 x3, A_m1 x2 from L2), W stages 50 / pair.
| 16k, in-process sweep (real A unless noted) | ms |
|---|---|
| Triton K1 (same process) | 1.45-1.60 |
| v2 full, EPI_WG 1 (synthetic A) | 1.87 |
| v2 full, EPI_WG 2 / + AST 8 WST 4 | 1.52-1.65 / 1.46-1.65 |
| v1 full EPI_WG 2 | 1.61 |
| probe 17 (MMA only + handoffs, no TMA / epilogue) | 0.66-0.80 (raw 2-CTA MMA rate: 0.60) |
| probe 49 (same, one acc handoff per pair) | 0.80 (synthetic) vs 0.86 probe 17 |
| probe 5 (TMA only) | 0.70-0.75 (v1: 0.55) |
| probe 20 (epilogue only) EPI_WG 1 / 2 | 0.70-0.80 / 0.40 |
| probe 4 (TMA + epilogue, no MMA) EPI_WG 2 | 1.15-1.21 (AST 8 WST 4: 1.05) |
| probe 6 (= 4 with A from L2) | 1.17 -> HBM A read not the limit |
Every component roughly ADDS instead of overlapping -> explained by the power cap (each probe alone already runs
near 1 kW).

## v2 tuning (burst timing, 16k L2 real A; Triton 1.278-1.281 in the same processes)
| config | ms |
|---|---|
| A0POL 0 (all A evict-first) / 1 (no hint on Q0) / **2 (evict-first only on last use)** | 1.386 / 1.339 / **1.245** |
| A0POL 1 / 2 probe 5 (TMA only) | 0.571 / 0.488 (A_m1 re-read in Q4 was missing L2 with evict-first in Q3) |
| A0POL 2 probe 4 (TMA + epilogue) | 0.891 |
| AST/WST 8/4 (default), 6/6, 9/4, 10/3, 6/4 (EPI_WG 2) | 1.244, 1.267, 1.248, 1.270, 1.278 |
| SUBW 32 | 1.244 (same) |
| EPI_WG 1 / 2 / **4** (SUBW 16) | 1.650 / 1.245 / **1.147** |
| EPI_WG 4: SUBW 8 / 32, AST 9, AST 6 WST 6 | 1.155 / 1.165, 1.152, 1.181 |
| EPI_WG 4 probes: 1 (no epi) / 4 (no MMA) / 20 (epi only) | 0.906 / 0.802 / 0.328 |

## MMA-warp timeline (22:50, `k1_cute_tl.py` = k1_cute + clock64 timers, `benchmarks/uma_fused/tl_k1c.py`)
Leader MMA warp, 16k L2 real A, burst: total 1761 kcyc; blocked on A full 23 %, on W full 7.4 %, on acc (region
free) 22.7 % (A wait max/min over CTAs 425 / 365 kcyc -> no big CTA imbalance). => co-limited by the A feed and by
the epilogue (regions not drained in time: the epilogue slows ~2.4x when it shares the memory system with the TMA
loads: TMA + epilogue probe 0.80 vs epilogue alone 0.33). Pass order K1C_ORDER=1 (gate z0a m1h0 m1h1 z0b m2, fewer
"short pass between two 256-col passes" spots) is WORSE: 1.267 vs 1.142 (z0b's A_m0 re-read now misses L2).

## v3 (slot ring) and split-TMA experiments (22:30-22:40) -- both rejected
* v3 = `k1_cute_v3.py`: TMEM as 4 x 128-col slots (4 one-stage acc pipelines), passes [gate + z0b: 3 slots] [z0a 2]
  [m1h0 2] [m1h1 2] [m2 2 + dummy]; A loads 64 / pair (was 76), no z0b-only pass. Correct first try (same errors as
  v2), but 1.51 ms (v2 1.15): passes wait for slots of the immediately preceding pass (bubbles); its TMA + MMA probe
  0.92 = v2 0.91 -> the A-traffic cut did not help the MMA feed either.
* K1C_SPLIT_TMA=1 (W loads in their own warp, rings fill independently): probe 1 unchanged 0.906, full 1.33 (worse).
* v1 (all N=256, z0b padded) burst: probe 1 0.93, full EPI_WG 4 1.25 -> N=256 (less SMEM operand traffic) no gain.

## Next steps (for the next session)
0. The two measured limiters: A starvation (23 % of MMA-warp time) and region waits (23 %). Ideas: (a) smaller /
   finer epilogue chunks per region with early partial release is impossible (whole-region MMA), but a 3rd region is
   possible if the m1 / m2 dedup passes use N=64 halves (re 64 + im 64 = 128 cols) -> regions of 128 / 256 cols;
   (b) move A to L2 earlier (prefetch of the next pair tile's A_m0 / A_m1 with cp.async.bulk.prefetch.L2 issued by
   the TMA warp a pass ahead) to shorten A latency without SMEM cost; (c) a 1-CTA variant to quantify the pair
   lockstep.
1. Cut L2->SMEM A traffic (the m0 passes starve the MMA: 1 A + 1 W per 8 N=128 MMAs, z0b pass 2 A per 8):
   TMEM as a ring of 4 x 128-col slots (one 1-stage acc pipeline per slot, epilogue releases slots as drained);
   passes [gate + z0b 3 slots] [z0a 2] [m1h0 2] [m1h1 2] [m2 2] -> A_m0 read 2x instead of 3x (A loads 64 vs 76 / pair),
   and a pass can start as soon as its slots are free (always >= 1 slot of overlap).
2. 4-CTA clusters (2 pairs) with W TMA multicast across the pairs (CUTLASS dense_gemm_persistent cluster (4,1) +
   2cta): W L2->SMEM bytes halve again (1.6 -> 0.8 MB / pair). Needs separate pipeline masks for A (pair-only) and W
   (multicast) -- PipelineTmaUmma computes masks for a GEMM AB pipeline; check what it signals for A.
3. Epilogue: 4 WGs (16 epilogue warps) are needed for write throughput; maybe TMA bulk S2G stores of the contiguous
   per-pass ilv chunk (a pass's output for one tile is 32-64 KB contiguous in save_z) from an SMEM staging buffer
   would free the epilogue warps (SMEM is tight: A 128 KB + W 64 KB).
4. Re-measure e2e and power: if the e2e is power-capped, energy (fewer bytes moved) matters more than burst speed.
5. (done 22:50, see MMA-warp timeline) clock64 timeline of the leader MMA warp (time blocked in a_cons / w_cons / acc acquire
   per pass, into a debug tensor) to see why TMA + MMA do not overlap (0.91 vs MMA-only 0.67 / TMA-only 0.49).
   Suspects: pair lockstep (leader waits for the slower CTA's TMA), HBM latency spikes on A (the A ring is 8 k-steps
   ~ 2 us of MMA), the single TMA thread. A 1-CTA variant of the same kernel (cta_group::1, M=128, N=256, same pass
   table) would isolate the lockstep cost.
6. Rejected / measured: v3 slot ring (1.51), split TMA warps (1.33), v1 all-N=256 (1.25), A0POL 0/1, EPI_WG 1/2,
   SUBW 8/32, AST/WST other than 8/4.
