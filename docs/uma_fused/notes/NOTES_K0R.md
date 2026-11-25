# NOTES_K0R — CuTe DSL K0r: radial fc3 GEMM (tcgen05 -> TMEM) fused into K0 (worktree k0r, GPU 1)

Agent started 18:02 UTC 2026-11-24 (job ends 19:57, stop runs ~19:45). No commits. `source wt_env.sh`;
timing runs under `flock /mnt/home/hqin1/data/uma_fused/gpu1.lock`.

## TL;DR (19:00)
* `k0r_cute.py` (CuTe, tcgen05): radial = h[pc] . W_last^T + b on tensor cores into TMEM (8 units of N=192 per 128-edge
  tile), two-phase epilogue (TMEM -> FP16 -> SMEM by lane=edge; then 8 edges x 4 lanes x 8 channels per warp instruction
  for the x gathers / rotation / coalesced A and R stores, .cs streaming stores). Writes A [Ep,2304] AND the FP16 packed
  radial for S3 (backward unchanged, same peak memory) — that beat no-save + bwd recompute (1.13 + 0.63-0.75 ms).
* 16k kernel: rad_gemm 0.627 + K0 1.116 = **1.745 -> 1.365 ms/layer** (no-save variant 1.13); 2k 0.271 -> 0.227.
  Write roofline for A + R (4.76 GB) ~1.25 ms. Pipeline (profiler): fwd kernels 4.66 -> ~4.28 ms/layer.
* A vs K0: rel 9.3e-7 (2k) / 5.9e-6 (16k), 4e-4 of entries differ by 1 FP16 ulp (radial GEMM accumulation order);
  R vs rad_gemm 1-ulp diffs in 5.9e-4 of entries. test_rad_fold 2k all 4 layers: errors = NOTES_MERGE fold, bitwise repro.
* e2e TF32 compiled cap+epoch 16k: gemm 58.24 / 58.40 / 58.56 vs **k0rc 57.73 (CPL4,wb) / 56.96 (CPL4,.cs) / 56.42 (final)**
  ms/predict (-2.1 ms, fairchem 121.1), forces vs fairchem 1.04e-3 / 5.4e-3 (gemm 1.03-1.06e-3). 2k host bound: 14.0 both.
* **Default RAD_FWD=k0rc now** (gemm if RAD_SPLIT=1). Wired in the eager op path and cap mode (hooks `radial_fill` ->
  stages h in `blk._hbuf`, `k0_fill` in `fused_block_v3._fwd_graph_body`). Revert: RAD_FWD=gemm or the
  `.fused_block_{rad,v3}_pre_k0rc_backup.py` copies.
* Resume: unit `python benchmarks/uma_fused/bench_k0r_cute.py --capture $UMA_CAP16K --layer 2` (synthetic h) or
  `--capture $UMA_CAP2K --hcap /mnt/home/hqin1/data/uma_fused/uma_capture_2k_h --layer 1`; e2e `./run_k0r_e2e.sh <tag>`
  (env MODES / SYSTEMS); knobs K0RC_{CPL,PB,PU,REPI,SDW,WKT,WST,STCS,WCP}.
* Next steps: (1) cap mode copies h (fp32 [E,128], ~0.1 ms/layer at 16k) into the fixed `_hbuf` because cute.compile
  specialises on h's shape — let the radial MLP write into the static buffer or compile with a dynamic E; (2) h could
  be FP16 from the MLP (halves the producer read); (3) remaining gap to the write roofline ~0.1 ms: x-gather latency with
  8 epilogue warps (producer warps 8-11 and 14-15 are idle most of the time -> could take part in phase 2);
  (4) K0r + K1 merge (A round trip 2.86 GB w + r) is the bigger fish.

## Goal
rad_gemm (0.63 ms) + K0 (1.12 ms) = 1.75 ms/layer at 16k -> ~1.2 ms with a CuTe K0r on 128-edge tiles that
computes radial = h_tile . W_last^T (+b) on tensor cores into TMEM and does the K0 rotate/scale epilogue from TMEM.

## Budget reasoning (backward needs radial)
S3 reads the FP16 packed radial [Ep,1536]. Options: (a) K0r also writes r16 once (1.9 GB write; removes only the
K0 r16 READ (1.9 GB) + rad_gemm's separate pass) or (b) K0r writes no r16 and the bwd recomputes it (rad_gemm
0.63 ms in the bwd) -> fwd+bwd gain = (rad_gemm+K0) - K0r_nosave - 0.63. (a) wins unless K0r_nosave is
< K0r_save - 0.63. Roofline (HBM): K0r save = A 2.86 GB w + r16 1.9 w + D 0.2 + h 0.3 r ~= 1.25 ms;
no save ~0.8 ms.

## Files
* `dynamis_model/src/dynamis_model/nnp/uma_fused/k0r_cute.py` — CuTe kernel + `permute_w` + `k0r_cute(...)` wrapper.
  Units: 8 per tile = (side, 32-channel quarter), N = 192 (6 radial rows x 32 ch), W_last rows permuted on host.
  Warps 0-3 / 4-7 epilogue (even/odd units, TMEM buffer at col 0 / 256), 8-11 h producers, 12 MMA, 13 TMA.
* `benchmarks/uma_fused/bench_k0r_cute.py` — A / R vs rad_gemm + K0 (bitwise / rel), repro, timing.

## Experiments
### K1 (18:10) v1 (lane = edge epilogue, direct 16 B global stores per thread, SUBW=8)
Correct on the first run: 2k L1 (real h): R vs rad_gemm rel 2.1e-6 (5.9e-4 of entries differ by 1 FP16 ulp:
accumulation order), A vs K0 rel 9.3e-7, bitwise repro. 16k: A rel 5.9e-6.
**Timing 16k: 6.11 ms (save R) / 3.70 ms (no save) vs ref 1.74 ms** -> per-thread scattered 16 B stores / x loads
(lane = edge => each warp instruction touches 32 rows) + only 8 epilogue warps.
### K2 (18:20) SUBW / setmaxnreg on v1: SUBW=16 (32 B stores): 3.76 / 3.31 ms; + REPI=168: 3.65 / 2.73 ms.
### K3 (18:30) v2 = two-phase epilogue (`k0r_cute_v2_pairs.py`): phase 1 (lane = edge) TMEM -> +bias -> FP16 -> SMEM sR
(row stride 200 halves, warp-local rows; D coefs -> sDw per tile), acc released right after phase 1; phase 2: warp
instruction = 2 edges x 16 lanes x 2 channels (coalesced 64 B row segments for x loads, A and R stores). Correct
(A rel 3.1e-6 vs K0, R 1-ulp diffs 5.9e-4 of entries, repro). 16k: 2.86 / 2.34 ms.
Probes (16k, save/nosave): no x loads 1.16/0.99; no A stores 1.93/1.28; no x + no A 0.78/0.58; no phase 2 at all
0.57 => x gather LATENCY dominates (8 epilogue warps/SM); without x the kernel is at ~4.1 TB/s write (A+R 4.76 GB).
With PB edge-pairs' x loads issued first: PB=2 1.83 / 1.32 ms; PB 4/8 worse (spills: ptxas -v 1.4 KB spill at PB=2).
### K4 (18:50) v3: phase 2 with CPL channels per lane (CPL=8: 8 edges/instr, 16 B accesses; `k0r_cute_v3_c8.py`)
| CPL | PB | REPI | save R | no save |
|---|---|---|---|---|
| 8 | 1 | 168 | 1.83 | 1.59 |
| 8 | 2 | 168 | 3.10 | 2.17 (spills) |
| **4** | **1** | **168** | **1.568** | **1.219** |  <- `k0r_cute_best_1.57.py`
| 4 | 2 | 168 / 200 | 1.70 / 1.89 | 1.43 / 1.59 |
| 8 | 1 | 200 | 1.94 | 1.52 |
(ref rad_gemm 0.627 + K0 1.116 = 1.745 ms.) REPI 200 (=> producers/ctrl at 56 regs) is slower than 168.
### K5 (18:25-18:30) integration (`RAD_FWD=k0rc`, CPL=4) + verification
* `fused_block_rad.py`: `RAD_FWD=k0rc` branch in `_fwd_rad` (K0r writes A + r16 for S3 when RAD_SAVE_R=1);
  cap mode: `radial_fill` stages h into a fixed buffer `blk._hbuf` [Ep_cap,128] fp32, new hook `blk.k0_fill(g, x16, A, cnt)`
  called by `fused_block_v3._fwd_graph_body` instead of K0 (writes A and gs["r"]). Backups:
  `.fused_block_rad_pre_k0rc_backup.py`, `.fused_block_v3_pre_k0rc_backup.py`. V3 / RAD_FWD=gemm unchanged (hook None).
* `test_rad_fold.py` 2k, all 4 layers (logs/k0r_test_2k_layers.log + L1 run): rel errs IDENTICAL to NOTES_MERGE fold rows
  (L0 3.21e-4/6.72e-4/4.63e-4/2.31e-3/6.75e-4, L1 4.62e-4/7.09e-4/6.15e-4/1.25e-3/8.79e-4, L2 5.63e-4/..., L3 2.61e-4/...),
  bitwise reproducible.
* profiler, 16k fwd (eager op, `benchmarks/uma_fused/prof_k0r_fwd.py`): gemm: rad_gemm 0.625 + K0 1.124, K1 1.255, K2 1.653;
  k0rc: K0r 1.563, K1 1.272, K2 1.728 (K2 +0.075 ms in this config, unexplained; L1/L2 state?) -> fwd only -0.1 ms.
### K6 (18:35-18:45) SMEM diet (SMEM shares the 256 KB with L1 -> x / D hit rate)
* probe 4 (no phase 2) with W_STAGES 2 -> 3: 0.575 -> 0.35 ms (W_last streaming from L2 is latency bound in the skeleton),
  but in the full kernel phase 2 dominates.
* `K0RC_SDW=0` (D coefficients read from global in phase 2 instead of an SMEM copy; -36 KB SMEM): 1.49 (WST 2) /
  1.546 (WST 3) vs 1.568 => less SMEM = more L1 wins. Now default.
* W stage K (K0RC_WKT 64 / 32) x stages: 64x2 **1.468** / 1.227 nosave, 32x2 1.493, 32x3 1.478, 32x4 1.486 (noise ~0.02).
  Best = `k0r_cute_best_1.47.py` (CPL 4, PB 1, REPI 168, SDW 0, WKT 64, WST 2).
* more in-flight variants are worse with save R (register pressure): PB 2 / REPI 184: 1.97 (nosave 1.27); PU 2: 2.08 (1.22).
* 2k (L1, real h): ref rad_gemm 0.108 + K0 0.161 = 0.271 ms -> K0r 0.236 (save) / 0.201 (no save).
### Backward budget (decision)
K0r keeps writing the FP16 packed radial once (gs["r"] / state r16) -> S3 unchanged, peak memory unchanged.
No-save alternative: K0r 1.227 + bwd recompute (rad_gemm 0.63 / cuBLAS addmm+gather 0.75) = 1.86-1.98 ms > 1.47 (save).
### K7 (18:33-) e2e `./run_k0r_e2e.sh e1` (16k then 2k, k0rc then gemm, cap+epoch, iters 20) -> logs/k0r_e1_*.log
New knobs added (untested at the time): K0RC_STCS (A/R stores .cs/.cg), K0RC_WCP (W TMA evict_last on/off).
| e1 (18:33-18:40) | 16k k0rc | 16k gemm | 2k k0rc | 2k gemm |
|---|---|---|---|---|
| fused ms/predict | **57.73** | 58.24 | **14.03** | 16.13 |
| fairchem (same run) | 121.50 | 120.83 | 22.68 | 22.13 |
| forces rel / max abs vs fairchem TF32 | 1.05e-3 / 5.62e-3 | 1.06e-3 / 5.14e-3 | 8.18e-4 / 4.16e-3 | 8.59e-4 / 5.18e-3 |
| energy diff | 1.22 eV (7.4e-8) | 1.20 eV (7.3e-8) | 0.109 eV | 0.097 eV |
Forces unchanged vs the gemm path (fairchem TF32 run-to-run 8.3e-4). "forces bitwise reproducible: False" in BOTH modes
and also in int2's merge_e1_fold1 log (pre-existing, e2e-level; the op itself is bitwise repro in test_rad_fold).
2k is host bound / noisy (int2 NOTES: 15.85-16.5) -> repeat needed.
### K8 (18:40-18:45) store cache modes (`K0RC_STCS`) / W evict_last (`K0RC_WCP`), 16k unit (save / nosave)
STCS 0 (write-back) 1.506 / 1.222; **1 (.cs streaming) 1.388 / 1.207**; 2 (.cg) 1.500; 3 (R .cs, A wb) 1.470;
WCP 0 (no evict_last on W) 1.503 (no effect). In the fwd pipeline (prof_k0r_fwd.py, 16k): STCS 1: K0r 1.380, K1 1.258,
K2 1.643 (K2 within its own +-0.1 noise; the K5 "+0.075" was noise) => fwd kernels 4.66 -> 4.28 ms/layer (-0.38).
**Default now STCS=1** -> `k0r_cute_best_1.38.py`. test_rad_fold 2k L1 with it: errors identical, bitwise repro.
### K9 (18:43-) e2e repeat `MODES="gemm k0rc" ./run_k0r_e2e.sh e2` (STCS 1) -> logs/k0r_e2_*.log
| e2 (18:43-18:50, STCS 1, CPL 4) | 16k gemm | 16k k0rc | 2k gemm | 2k k0rc |
|---|---|---|---|---|
| fused ms/predict | 58.40 | **56.96** | 14.05 | 13.99 |
| fairchem | 121.07 | 121.21 | 22.42 | 21.62 |
| forces rel / max abs | 1.03e-3 / 4.84e-3 | 1.04e-3 / 5.20e-3 | 8.23e-4 / 4.38e-3 | 8.30e-4 / 4.17e-3 |
=> 16k -1.4 ms/predict; 2k host bound (no change; e1's 16.13 for gemm was noise).
### K10 (18:50-18:55) CPL 8 vs 4 with STCS 1 + SDW 0 (16k unit, save/nosave): CPL 8 1.361/1.134, 1.365/1.132, REPI 200 1.367;
CPL 4 1.386/1.200, REPI 152 1.395, 184 1.404. **Default now CPL 8** -> `k0r_cute_best_1.365.py`. 2k: 0.227 vs ref 0.271.
**RAD_FWD default switched to k0rc** (gemm when RAD_SPLIT=1, which k0rc does not support). test_rad_fold 2k, all 4
layers, defaults (logs/k0r_test_2k_layers_final.log): errors = NOTES_MERGE fold rows (L2 dwigner 6.93e-4 vs 6.92e-4),
all bitwise reproducible.
e3 (18:53, defaults = CPL 8, STCS 1): 16k k0rc **56.42 ms/predict**, forces 1.04e-3 / 5.43e-3, energy 1.09 eV (6.6e-8).
e3 gemm (18:57): 58.56 ms/predict (fairchem 121.08), forces 1.06e-3 / 5.04e-3 => k0rc -2.1 ms/predict at 16k.
