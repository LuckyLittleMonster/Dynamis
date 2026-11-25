# NOTES_K2B — cut K2's conv2 cost. Agent k2b, 2026-11-24 19:50- UTC, worktree k2b (copy of int2 + k2w), GPU 2 (flock gpu2.lock)

## STATUS (read first)
**Best: `cute_block_fwd_k2b.py` (defaults; copy `cute_block_fwd_k2b_best_3.58.py`), same call signature as k2w;
library switch `DYNAMIS_UMA_K2=cute_block_fwd_k2b` (fused_block_v3 imports any module name; default there is still k2w —
coordinator: flip the default in `fused_block_v3.K2_MODULE` when merging).**
* What it is: K2w + (a) **K2B_DYNKV=1**: each conv2 row's V-stage loop is a runtime loop (8 MMAs unrolled inside) instead of
  304 fully unrolled MMAs per tile, and (b) setmaxnreg 192 / 64 / 64 (epilogue WGs / idle warps 8-11 / control WG; k2w 208/48/48).
  Root cause found with `ptxas -v` + SASS: the MMA warp (control WG @48 regs) spilled heavily (3.9 KB/thread; LDL/STL +
  R2UR.FILL between consecutive UTCHMMAs), so MMA *issue* was on the per-row chain. Now 2.2 KB spills.
* In-process A/B (same session, logs/k2b_final.log): **16k forward 3.576-3.62 vs k2w 3.62-3.68 ms; 2k 0.564-0.566 vs 0.583-0.584**;
  K2 alone 2k 0.168-0.169 vs 0.183-0.184 (-8 %).
* Correct: node messages 2k L0-3 3.07/4.39/5.29/2.54e-4, 16k --max-edges 200000 4.37e-4 (= k2w exactly), bitwise repro;
  library autograd_v3 2k L1 --op unchanged errors, repro, op == apply (exp. 10).
* **e2e canonical 16k (TF32 compiled, RAD_FOLD=1, cap+epoch+whole-graph), two A/B sessions: k2b 51.79 / 51.71 ms (steady 51.33 / 51.65)
  vs k2w 52.12 / 52.22 (steady 51.87 / 51.93)** (logs/k2b_lib_e2e.log, logs/k2b_e2e16_2.log),
  forces vs fairchem 1.05e-3 (unchanged), fairchem 120.7. **2k e2e: k2b 9.59 / 9.57 ms vs k2w 9.71** (steady 9.59/9.63 vs 9.72; fairchem 21.9).
* The task's main idea (N=256 conv2 pairs in m2/m0) and the other overlap ideas are all SLOWER (exp. 1-5): TS MMAs run at full
  rate for N=64/128/256 (exp. 2: no per-instruction penalty to remove), and every attempt to overlap more (2 Q buffers, 2 MMA warps,
  2 sB3/sA3 buffers, split z/Q handshakes) lost. SO(2) V dedup was not attempted (needs two Q rows resident in m1: no TMEM room;
  it only saves V L2->SMEM bytes, not MMAs).
* Open (next agent): (1) remaining MMA-warp spills (2.2 KB): ptxas compiles the role regions for min(budgets of all warps that can
  reach them) — giving the control WG more registers needs idle warps >= control (IDLE_LATE trick failed, exp. 17); a 2-WG layout
  without idle warps (e.g. 384 threads: 2 epilogue WGs + 1 control WG, entry 168 regs) may fix it. (2) WG1 coef "stores" take
  1-2 us/row even with no MMAs and L2-hot Dinv (exp. 6) — unexplained; WG1 gates the next conv2 only through the shared acc
  barrier, and splitting that (K2B_ZR) did not help, so it is probably not on the chain. (3) RED=0 "race" (NOTES_K2): NOT reproduced with today's k2w
  defaults (K2W_RED=0 on k2w: 4.39e-4, bitwise repro) and RED=0 is now SLOWER (k2w 0.193 vs 0.184, k2b 0.187 vs 0.168), so moot.
  Lesson (exp. 19): a Python list comprehension inside traced kernel code silently produced a wrong sub-tile set (RED=0 gave 6.7e-1);
  use module-level helpers / range_constexpr. The AB2 (PAIR=0) non-reproducibility may be a similar trace-time artefact.

## Setup
`source /mnt/home/hqin1/git/Dynamis-wt/k2b/wt_env.sh; export TILE_LOCAL=1; unset R_ILV`
`K2_MOD=<module> flock /mnt/home/hqin1/data/uma_fused/gpu2.lock timeout 600 python benchmarks/uma_fused/test_block_fwd_b4.py --capture $UMA_CAP16K --no-ref`

## Files
* `dynamis_model/src/dynamis_model/nnp/uma_fused/cute_block_fwd_k2b.py` (new; env flags documented in its docstring), best copy `cute_block_fwd_k2b_best_3.58.py`.
* `benchmarks/uma_fused/test_block_fwd_b4.py`: + `AB_K2CFG="name:K=V,..;name2:.."` (in-process A/B of env configs of K2_MOD),
  `RPROBE=1` (with K2B_RPROBE=1/2/3: per-row clock stamps of WG0 / WG1 / WG1 coef internals), `WAITS=1` (with K2_PROBE=128).
* `benchmarks/uma_fused/probe_ts_rate.py` (new): TS-MMA rate N=64/128/256.
* scripts: `run_t.sh <module> <2k|16k> [args]` (env passes through), `run_k2b_lib.sh` (autograd_v3 + e2e 16k A/B), `run_k2b_e2e2k.sh`.
* PTX/SASS dump: `CUTE_DSL_CACHE_DIR=<fresh dir> CUTE_DSL_KEEP=ptx CUTE_DSL_DUMP_DIR=<dir>` (a cached compile dumps nothing),
  then `ptxas -arch=sm_100a -v <ptx>` and `cuobjdump -sass`.

## Experiments
| # | what | 2k K2 / total | 16k K2 / total | correctness | notes |
|---|---|---|---|---|---|
| 0 | k2w baseline on GPU 2 (stand-alone K2), probe 64 (no MMAs) | | K2 1.387 / probe64 1.267; total 3.73 / 3.32 | | in-pipeline the MMAs cost ~0.4 ms |
| 1 | **K2B_PAIR=1** (N=256 TS MMA for (M7,M8), (M0,M1); Q2 at TMEM col 192 works; WG0 Q_A / WG1 Q_B, then red A (WG0 G^T) / red B (WG1 G^T)) | 0.196-0.199 (k2w 0.184) | AB total 3.81 vs 3.61 | 4.39e-4, repro (first try) | slower: row B's G^T waits for red A (single sB3/sA3). Also: WG1 writing whole G^T rows is NOT racy (unlike RED=0's channel split) |
| 2 | probe_ts_rate.py (new): TS MMA M=128, A in TMEM, back-to-back | | | | **N=64/128/256 all at full rate** (17/33/66 ns per MMA, ~2390 TF/s); SS N=64 25 ns. => fewer/bigger MMAs buy nothing per se; per tile conv2 232 x 33 ns = 7.7 us + red 72 x 25 ns = 1.8 us |
| 3 | K2B_AB2=1 (2 sB3/sA3 buffers, ZST 3) | PAIR=1: 0.241; PAIR=0: 0.222-0.232 | pair+AB2 AB 4.07 | PAIR=0 AB2=1 **NOT bitwise reproducible** (unresolved) | dead end |
| 4 | K2B_QDB=1 (m2/m0 rows alternate two N=128 Q accumulators: m2 [256,384)/[128,256), m0 [192,320)/[320,448); 2nd pipeline qb) | 0.192 | AB 3.68 vs 3.61 | correct, repro | TIMELINE: m2 unchanged, m0 slower |
| 5 | K2B_RW=1 (reduction MMAs from warp 15) | 0.207 | AB 3.70 | correct | slower |
| 6 | per-row clock probes (K2B_RPROBE=1/2/3, RPROBE=1): WG0 waits Q 0.7-3 us/row, Q read 0.05-0.15, G^T writes 0.15-0.37; WG1 coef "stores" 1-2 us/row (also with probe 64 and with L2-hot Dinv) | | | | K2B_CPF (prefetch all 35 Dinv coefs at tile start) no gain (+0.01 at 2k) -> default 0 |
| 7 | **ptxas -v**: k2w spills 3.9 KB/thread (3 KB stack); spills sit in the MMA-warp code (UTCHMMA region: R2UR.FILL/MOV.SPILL/STL/LDL; control WG @48 regs, 304 fully unrolled MMAs) | | | | idle 24 / ctrl 72 made it WORSE (0.323: code reachable by idle warps is compiled for 24); 184/72/72, 192/64/64 slower |
| 8a | conv2_q (QDB) dynamic too; QDB + DYNKV + 192/64/64 | 0.569 total (vs 0.564) | 3.60 (vs 3.56) | correct | QDB still slower |
| 8b | register split sweep with DYNKV (AB): 208/48/48, 192/64/64, 176/80/80 | 0.567 / 0.564 / 0.562-0.565 | 3.59 / 3.56-3.58 / 3.54-3.60 (noise) | | **default 192/64/64** |
| 9 | **k2b defaults (DYNKV, 192/64/64) correctness** (logs/k2b_correct.log) | 2k L0-3 3.07/4.39/5.29/2.54e-4, K2 0.168-0.169 (k2w 0.183) | 16k --max-edges 200000 4.37e-4 | all bitwise repro (= k2w exactly) | copy `cute_block_fwd_k2b_best_3.57.py` |
| 10 | library `DYNAMIS_UMA_K2=cute_block_fwd_k2b test_autograd_v3.py --capture 2k --layer 1 --op` (logs/k2b_lib_e2e.log) | out 4.39e-4, dx 6.80e-4, dwigner 6.16e-4, dwigner_inv 1.05e-3, dradial 8.18e-4 (unchanged), repro, op == apply; fwd+save 0.728, fwd+bwd 1.445-1.52 ms | | | |
| 11 | e2e canonical 16k (logs/k2b_lib_e2e.log) | | **k2b 51.79 (steady 51.33) vs k2w 52.12 (51.87)** | forces 1.05e-3 (unchanged) | fairchem 120.7 |
| 12 | final in-process AB (logs/k2b_final.log) | k2b 0.564-0.566 vs k2w 0.583-0.584 | k2b 3.576-3.62 vs k2w 3.62-3.68 | correctness re-run: unchanged, repro | |
| 14 | K2B_ZR=1 (zr pipeline: epi "z written" / MMA release "conv2 done"; qq pipeline Q full/free for WG0 only, WG1 out of the Q handshake) | 0.563-0.564 vs 0.564-0.565 | 3.58-3.61 vs 3.55-3.61 | correct | no gain -> off. Row probe: WG0 still waits 1-3 us for Q in m1 |
| 15 | K2_PROBE=128 WAITS=1 (MMA-warp wait cycles, CTA 0, stand-alone 16k): acc acq (Q free / z ready) 284 us, ab3 full 152 us, V stage 129 us | | of ~1.1-1.4 ms | | the MMA warp is busy issuing the rest of the time (~0.1 us per MMA incl. spills) |
| 16 | K2B_DYNKV=2 (stage 0 unrolled, runtime loop with loop-invariant mma state) | 0.179 | | correct | more spills (4.1 KB) -> off |
| 17 | K2B_IDLE_LATE=1 (idle warps dec at kernel end, control 104 regs) | 0.174 | | correct | MMA region spills MORE -> ptxas does not give it the control budget; off |
| 18 | K2B_DYNRED=1 (reduction kb loop at runtime) | 0.563 vs 0.564 | 3.58 vs 3.57 | correct | noise -> off |
| 20 | e2e 16k 2nd A/B, order k2w then k2b (logs/k2b_e2e16_2.log) | | k2w 52.22 (steady 51.93), **k2b 51.71 (steady 51.65)** | forces 1.05e-3 | fairchem 120.0-120.1 |
| 13 | e2e 2k A/B (logs/k2b_e2e2k.log, order k2b, k2w, k2b) | **k2b 9.59 / 9.57 ms vs k2w 9.71** (steady 9.59/9.63 vs 9.72) | | forces 8.2-8.4e-4 (unchanged) | fairchem 21.8-21.9 |
| 19 | K2W_RED=0 (channel-split Q/G^T) on k2w today: 4.39e-4, repro, K2 0.193 (RED=1 0.184). On k2b first 6.74e-1 deterministic = my bug: `sbs = [sb for sb in range(4) if ...]` list comprehension in traced code; replaced by module helper `_gt_subtiles(w)` -> RED=0 correct, 0.187 (slower than RED=1 0.168) | | | defaults re-verified after the fix (logs/k2b_final2.log: 2k L0-3 3.07/4.39/5.29/2.54e-4, 16k sub 4.37e-4, repro; AB 16k 3.56-3.64 vs k2w 3.62-3.67, 2k 0.564 vs 0.583; library logs/k2b_lib_final.log unchanged) | |
| 8 | **K2B_DYNKV=1**: conv2 V-stage loop as a runtime loop (`cutlass.range(n_kv, unroll=1)`, 8 MMAs unrolled inside) | **0.172**; AB total **0.567 vs 0.583** | AB total **3.575 vs 3.645** | 4.39e-4, repro | spills 3.9 KB -> 2.2 KB, stack 3072 -> 592 B. With 192/64/64 regs: 2k 0.564, 16k same |

Stopped experimenting 20:58 UTC. No runs pending.
