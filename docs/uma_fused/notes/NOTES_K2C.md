# NOTES_K2C — K2 MMA-warp spills / coef-WG stores. Agent k2c, 2026-11-24 21:42- UTC, worktree k2c (copy of int2 incl. k2b), GPU 1 (flock gpu1.lock)

## STATUS (read first)
**Best: `cute_block_fwd_k2c.py` (defaults; copy `cute_block_fwd_k2c_best_3.44.py`), same call signature as k2b; library switch
`DYNAMIS_UMA_K2=cute_block_fwd_k2c` (fused_block_v3 imports any module name; default there is still k2b -> coordinator flips
`fused_block_v3.K2_MODULE` when merging).** Defaults = k2b + K2C_384=1 + K2B_DYNRED=1 + K2C_DSM=1 + K2C_VKB=64, setmaxnreg 176/152.
* In-process module AB (logs/k2c_ab_final.log): **2k 0.539 vs k2b 0.560 ms; 16k 3.436 vs 3.533 ms** (B4 fwd total, layer 1).
* **e2e canonical (same session): 16k 49.24 ms (steady 49.31) vs k2b 49.81; 2k 9.10 (9.11) vs k2b 9.21 (9.18)**; forces vs fairchem unchanged
  (1.05e-3 / 8.5e-4); library autograd_v3 errors unchanged, bitwise repro, op == apply (exp. 13-14).
* Correct: node messages 2k L0-3 3.07/4.39/5.29/2.54e-4, 16k --max-edges 200000 4.37e-4 (= k2b exactly), all bitwise repro.
* (1) MMA-warp spills: the hypothesis (register budget via idle warps) was WRONG - at 384 threads / 120 regs the MMA region
  still spilled the same. Cause = loop-invariant MMA descriptors hoisted out of the tile loop (8 unrolled reduction kb per row x 9 rows);
  K2B_DYNRED=1 (runtime reduction kb loop) + control budget 152 -> MMA region LDL 5 / STL 0 (was ~214 / ~98).
* (2) coef WG: its per-row Dinv LDGs (uncoalesced, 324 B stride) were on the chain: DSM (TMA the tile's Dinv block to SMEM one tile
  ahead, warp 11 = the former idle warp) cut the MMA warp's ab3-full wait 156 -> 51 us. The STS themselves still take 1-2 us/row
  in the row probes even with SMEM-resident coefs (unexplained; STS.128 only, data in registers). NB the GPU is POWER-CAPPED in
  these loops (SW power cap 0x4, 1.66-1.81 GHz): probes that zero operands run faster for power reasons (exp. 9).
* (3) next: MMA warp now waits mostly on Q free / z ready (335 us of ~1.1 ms at 16k) and V stages (130 us); see Open.

## Open (next agent)
* Q handoff dominates the MMA-warp waits. K2B_QDB / K2B_PAIR / K2B_ZR / K2W_RED=2 re-tested on the new
  defaults: all slower (exp. 10, 15, 16). A real fix needs a 2nd Q accumulator in m1 (no TMEM room) or fewer V bytes per row.
* Why WG1's 4 STS.128 per row take 1-2 us (MIO/SMEM-port contention with the V TMA + TS-MMA B reads is my best guess).
* WG0 (176 regs) reloads ~13 spilled values per row (cheap LDL, after the G^T STS).

## Files
* `dynamis_model/src/dynamis_model/nnp/uma_fused/cute_block_fwd_k2c.py` (new; env flags in its docstring; diag K2C_NOCOEF / K2C_DBG timing only).
* `benchmarks/uma_fused/test_block_fwd_b4.py`: k2b's + COMPILE_ONLY=1, NO_TIME=1. Scripts: run_t.sh, dump.sh, mmaspill.sh, run_k2c_lib.sh,
  tools_k2c_sassmap.py.

## Setup
`source /mnt/home/hqin1/git/Dynamis-wt/k2c/wt_env.sh; export TILE_LOCAL=1; unset R_ILV`
* `./run_t.sh <module> <2k|16k> [args]` (= k2b's, gpu1 lock), `./dump.sh <module> <outdir>` (compile only via new harness flag
  COMPILE_ONLY=1, PTX + `ptxas -v` + SASS + LDL/STL counts), SASS region map: scratchpad `sassmap.py` (copied to `tools_k2c_sassmap.py`).
* harness `benchmarks/uma_fused/test_block_fwd_b4.py` = k2b's (AB_K2CFG, RPROBE, WAITS) + COMPILE_ONLY (original: `.orig_k2c`).

## Experiments
| # | what | 2k K2 / total | 16k total | correctness | notes |
|---|---|---|---|---|---|
| 0 | k2b ptxas -v (512 thr, 192/64/64) | | | | 600 B stack, 2404 B spill st / 3624 B spill ld; SASS LDL 590 STL 405 R2UR.FILL 251. By region: MMA warp (144 UTCHMMA) LDL ~214 STL ~98; epilogue WG0 (@192) LDL ~200 (Q/G^T/coef phases); TMA warps R2UR.FILL ~200 (cheap); out-of-line wait loops LDL/STL ~150 |
| 1 | **K2C_384=1** (384 thr: WG0/WG1 epi, control WG = warp 8 MMA, 9 V TMA, 10 zp/g TMA, 11 idle; entry 168, 192/120) | correct first try (2k L1 4.39e-4, repro) | | | ptxas: still 848 B stack, MMA region LDL 358 / STL 175 (120 regs!) => the budget was NOT the cause. SASS: the MMA warp keeps hoisted loop-invariant descriptors (8 reduction kb x A/B desc + idesc per MMA, R2UR per UTCHMMA) live across the tile loop |
| 2 | + **K2B_DYNRED=1** (reduction kb loop at runtime) | | | | MMA region LDL 78 / STL 45 at 120 regs; **LDL 5 / STL 0 at 176/152**; stack 240-272 B |
| 3 | AB (logs/k2c_ab1_*.log): k2b / 384 / 384+DYNRED / 384+DYNRED 176/152 | 0.561 / 0.562 / **0.554** / 0.553 | 3.547 / 3.537 / **3.502** / 3.504 (medians) | | spill fix = -7 us at 2k, ~-0.04 ms at 16k |
| 4 | row probes (K2B_RPROBE 1/2/3, 16k, logs/k2c_rprobe*.log) | | | | WG1 "stores" 1-2.5 us/row reproduced; CPF (coef prefetch at tile start) does NOT change it |
| 5 | probe **K2C_NOCOEF=1** (constant coefs, no Dinv loads; wrong results) | | AB **3.355 vs 3.45** (DSM) | | WG1 stores drop to 0.05-0.1 us/row => the coefficient path is on the chain |
| 6 | **K2C_DSM=1**: tile's Dinv block (41.5 KB fp32) TMA'd to SMEM one tile ahead by warp 11 ([Ep*9/8,72] view, box 144x72), WG1 reads its 35 coefs from SMEM at tile start | correct first try, repro | | | AB (logs/k2c_ab2.log): 2k **0.544** vs 384r 0.555 vs k2b 0.561; 16k **3.458** vs 3.495 vs 3.535. WAITS (K2_PROBE=128, logs/k2c_waits.log): MMA ab3-full wait 156 -> 51 us; Q-free/z 289 -> 335, V 106 -> 130 |
| 7 | WG1 stores still 1-1.8 us/row with DSM although the coefs are LDS'd at tile start (SASS checked) | | | | => NOT load latency (also not LDG sinking). STS.128 only, 2-4 per row. Stall moves between "select" and "stores" stamps (register WAR on the STS sources) => STS drain slowly from WG1 (MIO/SMEM port contention while conv2 + V TMA stream?). Unresolved; WG1 is mostly off the chain now (ab3 wait 51 us) |
| 8 | V ring stage size K2C_VKB 128/64/32 (same 64 KB), ZS2+WST3 (logs/k2c_ab3.log) | 0.545 / **0.538** / 0.543; zs2w3 0.562 | 3.43 / 3.45 / 3.47; zs2w3 3.55 | VKB 64 correct, repro | VKB 64: -7 us at 2k, 16k noise. ZST 2 + 3 V stages worse |
| 9 | diag 16k AB (logs/k2c_ab_diag.log): DSM 3.49 / K2C_DBG=1 lane-uniform coef chunk 3.41 / K2C_DBG=2 no coef stores 3.31 / NOCOEF 3.37 | | | wrong results (timing only) | **CONFOUNDED BY POWER**: nvidia-smi during the 16k loop shows clocks_event_reasons 0x4 (SW power cap), 770-960 W, SM clock 1.66-1.81 GHz (max 2.06) (logs/k2c_smi.log). Zero / constant coefficient operands toggle less -> higher clocks. Probes that change operand VALUES are not comparable |
| 10 | K2B_ZR=1 on the new defaults | | 3.476 vs 3.439 | correct | slower, off |
| 11 | **new defaults** (384, DYNRED, DSM, VKB 64, 176/152) correctness (logs/k2c_correct.log) | 2k L0-3 3.07/4.39/5.29/2.54e-4 | 16k --max-edges 200000 4.37e-4 | all bitwise repro (= k2b numbers exactly) | |
| 12 | **final module AB** (AB_K2MOD=k2b,k2c; logs/k2c_ab_final.log) | **0.539 vs 0.560** | **3.436 vs 3.533** (medians) | | copy `cute_block_fwd_k2c_best_3.44.py` |
| 13 | library `DYNAMIS_UMA_K2=cute_block_fwd_k2c test_autograd_v3.py --capture 2k --layer 1 --op` (logs/k2c_lib_e2e.log) | out 4.39e-4, dx 6.80e-4, dwigner 6.16e-4, dwigner_inv 1.05e-3, dradial 8.18e-4 (unchanged), bitwise repro, op == apply; fwd+save 0.728, fwd+bwd 1.36-1.40 ms (k2b: 0.728 / 1.445-1.52) | | | |
| 14 | **e2e canonical** (TF32 compiled, RAD_FOLD=1, cap+epoch+whole-graph; same session, logs/k2c_lib_e2e.log) | **2k: k2c 9.10 (steady 9.11) vs k2b 9.21 (9.18)**; fairchem 22.2/21.8 | **16k: k2c 49.24 (steady 49.31) vs k2b 49.81 (49.81)**; fairchem 120.2-120.4 | forces vs fairchem 16k 1.05e-3, 2k 8.5e-4 (k2b 1.04e-3 / 8.2e-4) | |
| 15 | K2B_QDB=1 / K2B_PAIR=1 (VKB 128) on the new defaults (logs/k2c_ab_qdb.log) | 0.543 / 0.580 vs 0.540 | 3.476 / 3.647 vs 3.443 | | still slower: off |
| 16 | K2W_RED=2 (WG0 writes G^T AND coefs, WG1 only z/gate/Y) (logs/k2c_ab_red2.log) | 0.590 vs 0.539 | 3.653 vs 3.426 | correct, repro | much slower: the coef work must stay on WG1 |
| 17 | setmaxnreg 176/152 vs 192/120 vs 184/136 (logs/k2c_ab_regs.log) | 0.539 / 0.539 / 0.539 | 3.46 / 3.45 / 3.45 | | noise; keep 176/152 (zero MMA-region spills) |

Stopped experimenting ~22:25 UTC. No runs pending.
