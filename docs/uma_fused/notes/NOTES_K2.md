# NOTES_K2 — K2 (conv2 + reduction) toward its floor. Agent k2, 2026-11-24 18:05- UTC, worktree k2 (copy of int2), GPU 0 (shared, flock gpu0.lock)

## STATUS (read first)
**Best: `cute_block_fwd_k2w.py` (defaults K2W_EPI2=1, K2W_RED=1, K2W_ZST=4, K2W_NOGATE=1, K2W_WST=2, K2W_QB=1, K2W_Y=0; copy `cute_block_fwd_k2w_best_3.58.py`), same
call signature as k2t, wired into the library via env `DYNAMIS_UMA_K2` (default k2w; `cute_block_fwd_k2t` = old).**
* Two epilogue warpgroups (warps 0-3 / 4-7; idle warps 8-11 and control warps @48 regs: 256*80 = 2*128*80 balanced),
  each with its own TMA zp/g ring (4 x 8 KB, EVICT_FIRST): z = act(zp)*g, the gate sigmoid registers and Y output are
  split by channel halves; per conv2 row WG0 reads Q + writes G^T, WG1 writes the Dinv coefficient buffer.
* 16k layer 1 B4 forward total (in-process A/B): **3.58-3.60 ms vs k2t 4.03-4.05** (K2 ~1.22 vs ~1.8);
  2k: **0.585 vs 0.656** (K2 0.184 vs 0.263). Per tile (TIMELINE, 16k, ZST 2 version): 36 us vs 47.
  e2e TF32 compiled cap+epoch RAD_FOLD=1: **16k 55.69 ms (k2t 58.19), 2k 14.19 (k2t 15.97)**; cap op level 16k fwd+bwd 9.04 vs 9.42.
  Also no gate handshake per tile (NOGATE) and a 4-stage zp/g ring per WG (ZST: 2 -> 4 was -0.15 ms at 16k).
* Correct: node messages = k2t exactly (2k L0-3 3.07/4.39/5.29/2.54e-4, 16k --max-edges 200000 4.37e-4), bitwise
  reproducible; library autograd/op/cap checks unchanged (exp. 18, 21); e2e exp. 22.
* Remaining per-tile time is the 9 conv2 -> reduce rows (~2/3); probe 64 (no MMAs) halves K2 -> the conv2 TS-MMA
  execution is on the row chain. N=64 half-rows (k2h) made MMAs 4x more expensive (dead end). Next ideas: merge two
  conv2 rows into one N=256 TS MMA in the m2 / m0 phases (TMEM room there: z <= 192 cols, Q256 at [192,448), Y [448,512));
  find the RED=0 race (channel-split G^T writes, ~-10 % K2 at 2k if fixed); SO(2) V dedup only after that.
Commands: `source wt_env.sh; export TILE_LOCAL=1; unset R_ILV; K2_MOD=cute_block_fwd_k2w flock /mnt/home/hqin1/data/uma_fused/gpu0.lock timeout 600 python benchmarks/uma_fused/test_block_fwd_b4.py --capture $UMA_CAP16K --no-ref`
(A/B: `AB_K2MOD=cute_block_fwd_k2t,cute_block_fwd_k2w` or `AB_K2ENV=K2W_ZST AB_VALS=2,4`; timing probes `K2_PROBE=64`).
Files to merge: `cute_block_fwd_k2w.py` (new), `fused_block_v3.py` (`K2_MODULE`/`_k2_host`), `fused_block_rad.py`
(`_fwd_rad` uses `_k2_host`), `benchmarks/uma_fused/test_block_fwd_b4.py` (new K2t signature + K2_PROBE).

## Setup
`source /mnt/home/hqin1/git/Dynamis-wt/k2/wt_env.sh; export TILE_LOCAL=1; unset R_ILV`
Harness: `K2_MOD=<module> flock /mnt/home/hqin1/data/uma_fused/gpu0.lock timeout 600 python benchmarks/uma_fused/test_block_fwd_b4.py --capture $UMA_CAP2K [--layer L] [--no-ref] [--max-edges N]`
* test_block_fwd_b4.py FIXED for agent B's K2t signature (cnt [1] int32 after dbg, stream after num_ctas): helper `_k2args`.
  (original kept as `test_block_fwd_b4.py.orig_k2`)

## New file
`dynamis_model/src/dynamis_model/nnp/uma_fused/cute_block_fwd_k2w.py` (same block_fwd_host signature as k2t). Env (compile time):
* K2W_WST (default 4): V weight ring stages (32 KB each; k2t = 2).
* K2W_EPI2 (default 1): two epilogue warpgroups (warps 0-3 channels 0-63, warps 4-7 channels 64-127), each its own TMA zp/g ring (K2W_ZST stages, default 2).

## Experiments
| # | what | 2k K2 / total | 16k K2 / total | correctness | notes |
|---|---|---|---|---|---|
| 0 | baseline k2t (int2 copy) | 0.263 / 0.665-0.670 | | node 4.39e-4 (2k L1), repro | |
| 1 | k2w EPI2, Q/G^T split by channel halves (K2W_RED=0) | 0.201-0.207 | | **WRONG**: 1-5e-3, not reproducible | race, see below |
| 2 | k2w EPI2=0, WST=4 (deeper V ring only) | 0.287 (worse) | | correct | deeper V ring hurts at 2k -> default WST 2 |
| 3 | diag (2k): WG0 all Q+G^T+Y / WG1 z-half only | 0.225-0.226 | | correct, repro | |
| 4 | diag: WG1 reads Q half but discards, WG0 writes all G^T | 0.227 | | correct | => WG1's *G^T SMEM writes* are what breaks (tcgen05.wait::ld + tcgen05 fences around the acc handshake did not fix it; root cause NOT found) |
| 5 | **k2w RED=1**: WG0 Q read + all G^T, WG1 coef (zero + Dinv loads + selects + sA3 writes), z / gate / Y split by channel halves | **0.225** / 0.631 | in-process A/B 16k: **k2w 3.86-3.89 vs k2t 4.05-4.08 total** (K2 1.62 vs ~1.8) | 2k L1 4.39e-4 (= k2t), bitwise repro | default now |
| 6 | k2w K2W_Y=1 (all Y by WG1) vs 0 (16k AB) | | 3.79-3.81 vs 3.80-3.82 | | noise -> default 0 |
| 7 | k2w K2W_WST 4 vs 2 (16k AB) | | 3.88-3.93 vs 3.87-3.90 | | V ring depth irrelevant at 16k, worse at 2k -> default 2 |
| 8 | correctness k2w default (2k all layers + 16k --max-edges 200000) | | | node 3.07/4.39/5.29/2.54e-4, 16k 4.37e-4 (= k2t exactly), all bitwise repro | logs/k2w_correct.log |

## Library integration (done in this worktree)
* `fused_block_v3.py`: env `DYNAMIS_UMA_K2` (default `cute_block_fwd_k2w`, `cute_block_fwd_k2t` = old) selects the K2 module
  (`_k2_host()`, used by `_fwd_b4` and `_fwd_graph_body`; compile-cache key includes the module).
  `fused_block_rad.py` `_fwd_rad` uses `_k2_host()` too. Originals: `*.orig_k2`.

## Open: the RED=0 race (channel-split G^T writes)
With WG1 writing G^T (sB3) channels 64-127 from its own Q read, results are wrong (1e-3..5e-3) and not
reproducible; WG1 reading Q and discarding it is fine, WG1 writing the coefficient buffer (sA3) is fine, WG1's
TMEM z stores / Y reads are fine. Added tcgen05.wait::ld and tcgen05 before/after_thread_sync fences around the
acc handshake (K2W_DBG=8): no fix. Root cause not found. If found, RED=0 gave 0.201-0.207 ms at 2k vs 0.225 (RED=1).
| 9 | library: `test_autograd_v3.py --capture $UMA_CAP2K --layer 1 --op` (k2w default) | fwd+save 0.899, fwd+bwd 1.71-1.76 ms | | out 4.39e-4, dx 6.80e-4, dwigner 6.16e-4, dwigner_inv 1.05e-3, dradial 8.18e-4 (= NOTES_MERGE regression exactly), repro, op == apply | logs/k2w_lib.log |
| 10 | cap mode op level `host_bench_v3.py --graph cap` | 2k wall 1.541 ms | 16k wall **9.306 (k2w) vs 9.419 (k2t)** | 16k bitwise == eager; 2k dDinv 7.6e-9 (pre-existing S0 cuBLAS M = N_cap, NOTES_B); repro | |
| 11 | TIMELINE (16k, CTA 0, per tile, us cumulative): k2t gate 1.6, m1 z 9.5, m1 red x4 22.6, m2 z 25.6, m2 red 31.9, s0 z 37.2, m0 red 45.2, Y 47.3 | | k2w: gate 1.0, m1 z 5.7, m1 red x4 18.4, m2 z 19.7, m2 red 23.8, s0 z 27.2, m0 red 34.3, Y 36.3 | | z phases halved; the 9 conv2/reduce rows are now ~2/3 of the tile (m1 ~3.1 us/row, m2 2.2, m0 2.4) |
| 12 | e2e uma-s-1p2 compiled TF32 `RAD_FOLD=1 e2e_forces.py --compile --graph cap --epoch --iters 20` (`./run_k2_e2e.sh`, logs/k2_e2e_*.log) | 2k: k2w 15.61 vs k2t 18.15 (2k e2e is noisy/host-bound; int2 had 14.15) | **16k: k2w 58.05 vs k2t 58.90 ms** (fairchem 121-122) | forces vs fairchem 1.04e-3 (16k) / 8.35e-4 (2k) = unchanged | |
| 13 | K2W_QB=1 (all 4 Q tcgen05.ld, one wait::ld, release, then convert) | 0.227 (= 0.225) | | correct | no gain -> Q read is not the chain's bottleneck. Default QB=1 (harmless) |
| 14 | probe 64 (no MMAs, pipelines intact), 16k stand-alone | | K2 1.04 vs 1.65-1.97 | | MMA execution (conv2 232 + red 72 instr/tile) is ON the per-row chain: conv2(R+1) cannot start before Q(R) is read (single Q accumulator) |
| 15 | **K2h** (`cute_block_fwd_k2h.py`): conv2 rows as two N=64 halves rotating through 3 x 64-col TMEM Q buffers (q pipeline 3 stages), V in 16 KB (64 x 128) stages x4, separate z-ready pipeline epilogue->MMA | 0.455 (k2w 0.225) | | correct first try (4.39e-4, repro) | probe 64 (no MMAs): k2h 0.150 vs k2w 0.145 => the N=64 TS-MMA conv2 itself costs ~4x more (0.30 vs 0.08 ms). Dead end (and exp. 13 shows the Q read it would hide is short anyway). Kept for reference, not wired |
| 16 | **K2W_ZST** (zp/g TMA ring stages per epilogue WG) 16k AB: 2 -> 3.79-3.83, **3 -> 3.63-3.68, 4 -> 3.63-3.69**, 6 -> 3.66-3.71 | 2k (ZST 4) K2 0.196-0.201; in-process AB total **k2w 0.596 vs k2t 0.655-0.658** | 16k stand-alone K2 1.35-1.49 (k2t ~1.8) | 2k all layers 3.07/4.39/5.29/2.54e-4, 16k sub 4.37e-4, all repro (logs/k2w_zst4_correct.log) | **default now ZST 4**; copy `cute_block_fwd_k2w_best_3.64.py` |
| 17 | ZST 4 + WST 4 | | SMEM 250880 B > 232448: launch fails | | WST stays 2 |
| 18 | library with ZST 4: autograd_v3 2k L1 --op | fwd+save 0.626, fwd+bwd 1.38-1.40 ms | cap op level 16k fwd+bwd wall **9.118** (k2t 9.419, k2w-ZST2 9.306); 2k 1.488 (1.541) | out/dx/dwigner/dwigner_inv/dradial = 4.39e-4/6.80e-4/6.16e-4/1.05e-3/8.18e-4 (unchanged), repro, op == apply; cap 16k bitwise == eager | logs/k2w_lib2.log |
| 19 | e2e (ZST 4, before NOGATE), same session, `./run_k2_e2e.sh` (logs/k2_e2e2.out) | 2k: k2w **14.17** vs k2t 15.97 (fairchem 22.0) | 16k: k2w **56.92** vs k2t 58.19 (fairchem 121.1) | forces vs fairchem 1.05e-3 / 8.3e-4 (unchanged) | |
| 20 | **K2W_NOGATE=1**: drop the per-tile gate acc handshake (pure sync: the gate sub-tiles only go to registers) | AB total 0.584-0.585 vs 0.597-0.599 | AB total **3.575-3.59 vs 3.63-3.67** | 2k correct, repro | default now 1 |
| 21 | final defaults (NOGATE 1, ZST 4): correctness + library | 2k all layers K2 0.183-0.184, total 0.585-0.587 (k2t 0.656) | 16k in-process AB **k2w 3.578-3.60 vs k2t 4.03-4.05** (K2 1.22 stand-alone) | node 3.07/4.39/5.29/2.54e-4, 16k sub 4.37e-4, repro; autograd_v3 errors unchanged, op == apply; cap 16k bitwise == eager, fwd+bwd wall 9.036 ms (k2t 9.419) | logs/k2w_nogate_correct.log; copy `cute_block_fwd_k2w_best_3.58.py` |
| 22 | **e2e final defaults** `./run_k2_e2e.sh` (logs/k2_e2e3.out, k2_e2e_cute_block_fwd_k2w_*.log) | 2k **14.19 ms** (k2t 15.97 same session; 2k e2e noisy) | 16k **55.69 ms** (k2t 58.19 same session; int2 record 57.40; fairchem 121.1) | forces vs fairchem 1.05e-3 / 8.31e-4 (unchanged) | |

Stopped experimenting 19:01 UTC. No runs pending.
