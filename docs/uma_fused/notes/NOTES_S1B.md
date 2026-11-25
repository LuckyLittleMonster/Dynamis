# NOTES_S1B — S1 (+S0) of the split backward toward ~1.0 ms at 16k

s1b agent, 2026-11-24 19:51- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/s1b`, GPU 3, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/s1b/wt_env.sh`; timing under `flock /mnt/home/hqin1/data/uma_fused/gpu3.lock`.
History: NOTES_KERN.md (S1 1.63 ms incl. S0), bwd `NOTES_BWD.md` R2.11 / R3.

## Status (keep current)
* File: `dynamis_model/src/dynamis_model/nnp/uma_fused/split_s1_mma.py` (same `s1_mma` signature; new env knobs
  default ON). Copy at session start: `split_s1_mma_s1b_start.py` (= `split_s1_mma_kern_best_1.63.py`).
* 16k L1 S1 incl. S0 (A/B tool, DHP=1): **1.63-1.66 -> 1.27-1.31 ms** (S0 0.25 -> 0.185 of that); S1+S2+S3 4.26 -> 3.92-3.93.
  Defaults now: CPW2=1, S0P=1, GRR=1, GKEEP=1, CPR=2 (with DHP); off: U2, DDS, ZPOL=1 (policy kept). Best copy `split_s1_mma_s1b_best_1.28.py`.
* Remaining kernel ~1.05 ms of which the dh write stream (1.63 GB FP16) alone is ~0.37 ms at write bandwidth: ~1.0 ms
  for S1+S0 needs S1+S2 fusion (dh never in HBM) or a different dh consumer, not more S1 tuning.

## Experiments (16k layer 1, `TILE_LOCAL=1 python benchmarks/uma_fused/bench_kern_stages.py --capture $UMA_CAP16K --stage s1 --cfg ...`, all cfgs `S1M_DHP=1`)
| # | variant | regs/spill | S1 incl. S0 | S1+S2+S3 | bitwise | notes |
|---|---|---|---|---|---|---|
| b0 | start (kern best) | 128/8 B | 1.620-1.662 | 4.26-4.28 | - | |
| b1 | ablation `S1M_ABL=128` (non-first-run Wt loads replaced by first-run regs; garbage) | | 1.454 | 4.106 | | => the on-demand global Wt loads of the 2nd/3rd target run of a warp cost ~0.19 ms |
| b2 | ablation `S1M_ABL=256` (only the first run processed; garbage) | | 1.441 | 4.04 | | multi-run cost is ALL in those Wt loads |
| b3 | **`S1M_CPW2=1`**: 2nd run's Wt words also prefetched by 16 B cp.async (buffer 1536 -> 2048 B per row per warp, 16 KB SMEM / block) | 128/0 | **1.509** (vs 1.628 same run) | 4.16 | yes | default; copy `split_s1_mma_s1b_best_1.51.py` |
| b4 | **`S1M_S0P=1`**: S0 prep = ONE Triton kernel (dOut -> l-blocked FP16 GEMM operand + ct as fp32 dot per (node,i)) instead of 3 `.to(fp16)` copies + SIMT fp32 sgemm for ct | | **1.441** (vs 1.508) | 4.09 | Wt bitwise, ct differs ~5e-7 rel (new ct err vs fp64 1.1e-7, old 4.8e-7) | S0 alone 0.28 -> 0.185 ms |

| b5 | ablations on b4: ABL=2 (gate-out global reloads off) 1.446 / ABL=4 (no dh stores) **1.073** / ABL=32 (no dDinv stores) 1.387 | | | | | dh write = 1.63 GB -> 0.37 ms ~ at write bandwidth (4.4 TB/s): a floor unless S1+S2 fuse |
| b6 | `S1M_U2=1`: runs 1 and 2 as straight-line code (run 2 always issued with false masks), loop only for >= 3 targets | 128/8 B | 1.461 vs 1.461 | | yes | no gain; default 0 |
| b7 | **`S1M_GRR=1`**: dgate epilogue reuses the gate words already in registers (gq5 / gq8 = last row of each gate group) instead of reloading 4 x LDG per gate per q | 127/0 | **1.378** (vs 1.461) | 4.03 | yes | default; copy `split_s1_mma_s1b_best_1.38.py` |
| b8 | **`S1M_GKEEP=1`**: gate words cp.async'd only for rows 1 / 2, kept in registers for the group | 126/0 | **1.372** (vs 1.385) | 4.02 (vs 4.05) | yes | default; copy `split_s1_mma_s1b_best_1.37.py` |

| b9 | `S1M_DDS=1`: dDinv rows staged in extra SMEM (5.2 KB/warp), full rows written coalesced, torch.empty (no memset) | | - | | | ptxas emitted the illegal LDGSTS (see pitfall) -> not measured |
| b10 | `S1M_ZPOL=0`: zp / gate cp.async.cg without L2 policy | | | | | builds clean (DDS=1 + ZPOL=0 still hit the bug on cpw16) |

| b11 | `S1M_DDS=2`: dDinv rows staged in the idle cp.async ring (8 rows / pass), full coalesced rows, torch.empty | 125/0 | 1.365 vs 1.365 | 3.991 vs 4.008 | yes | no gain; default 0 (cap mode returns ddinv[:E] only, so it would be safe) |
| b12 | `S1M_NBLK=5` (20 warps, 96 regs) | 96 / 170-360 B spill | - | | | ptxas LDGSTS bug pattern -> not runnable; spills anyway |
| b13 | **`S1M_CPR=2`** (rows prefetched 2 ahead, 3 x 2 KB buffers/warp; was neutral in NOTES_KERN s13, helps now that the per-row global loads are gone) | 126/0 | **1.275-1.31** (vs 1.35-1.38) | 3.93 (vs 3.98-4.0) | yes | DEFAULT; 9 rounds: 1.277 |
| b14 | CPR=2 + BT 64 / 32; CPR=1 BT 64 | | 1.274 / 1.306 / 1.362 | 3.916 / 3.937 / 3.981 | yes | BT irrelevant; keep 128 |
| b15 | CPR=3 (4 buffers, runtime `% 4` buffer index) | | 2.10 | 4.69 | yes | much worse |

| b16 | under CPR=2 (7 rounds): STCS=0 / ZPOL=0 / WEL=0 / DDS=2 | | 1.293 / 1.319 / 1.313 / 1.294 vs 1.307 | 3.90 / 3.90 / 3.93 / 3.91 vs 3.94 | yes | all noise (+-0.03); defaults unchanged |
| b17 | `S1M_ZPOL=0 S1M_WPOL=0` (no L2 policy on any cp.async -> no LDGSTS desc operand, sidesteps the ptxas bug) | 126/0 | 1.293 vs 1.261 | 3.894 vs 3.933 | yes | noise; useful to unblock variants that trip the bug |
| b18 | b17 + `S1M_NBLK=5` (20 warps/SM, 96 regs, 112 B spill) | 96 | **1.608** | 4.224 | yes | much worse: occupancy via forced register cap is a dead end (as NOTES_KERN s1-s5) |

S0 after S0P (profile, 16k): GEMMs 67.5 + 30.5 + 5.6 us (write-bound, ~4.5 TB/s), s0p prep 22.7 us (at its floor), tail zero 1.2 us
=> S0 GPU ~0.13 ms = floor for a materialised Wt; the 0.185-0.26 printed by the A/B tool includes launch gaps (gone in graph mode).

### Stage verification (defaults: CPW2, S0P, GRR, GKEEP; `./run_s1b_verify.sh` -> `logs/s1b_verify.log`, `S1M_DHP=1` harness)
2k L0 / L1 / L2 / L3 and 16k L1 --max-edges 200000: dx / dD / dDinv / dradial vs fp64 **identical to the NOTES_KERN table**
(2k L1 6.29e-4 / 5.81e-4 / 6.34e-4 / 7.35e-4; 16k 6.32e-4 / 5.70e-4 / 6.36e-4 / 7.27e-4), all bitwise reproducible.
2k timings: S1 0.248-0.264 (was 0.325-0.35), total S1+S2+S3 0.670-0.673 ms (was 0.735).
(This worktree's `test_split_bwd.py` lacked `--s1 mma`: replaced by the kern worktree's version; previous copy `test_split_bwd_pre_s1b.py`.)

Re-run with CPR=2 default (`logs/s1b_verify.log`; CPR=1 run: `logs/s1b_verify_cpr1.log`): errors identical, all reproducible,
16k --max-edges 200000 total 1.673 ms (S1 0.571, was 0.602).

### Library step (`./run_s1b_lib.sh new|old` -> `logs/s1b_lib_{new,old}.log`; old = `S1M_CPW2=0 S1M_S0P=0 S1M_GRR=0 S1M_GKEEP=0`)
| case | old | new | checks |
|---|---|---|---|
| autograd v3 2k L1 fwd+bwd (eager) | 1.465-1.483 | **1.409-1.455** | errors unchanged: out 4.39e-4, dx 6.80e-4, dwigner 6.16e-4, dwigner_inv 1.05e-3, dradial 8.18e-4; repro |
| autograd v3 2k L2 `--op` | 1.45-1.50 | 1.59-1.71 (eager 2k is host-noisy) | custom-op == apply bitwise; dx 7.12e-4, dwigner_inv 1.43e-3 (= NOTES_KERN) |
| autograd v3 16k L2 fwd+bwd | 7.94-8.10 | **7.81** | repro |
| host_bench cap 2k wall fwd+bwd | 1.469 | **1.407** | repro; **now bitwise == eager** (old: dDinv 7.6e-9 rel off: the ct SIMT sgemm picked an N-dependent algorithm; the Triton ct dot does not) |
| host_bench cap 16k wall fwd+bwd | 9.10 | **8.81** | bitwise == eager, repro |

With CPR=2 (`logs/s1b_lib_new.log`; CPR=1 run in `logs/s1b_lib_new_cpr1.log`): 2k L1 1.411-1.454, 16k L2 **7.74-7.78**,
cap 2k **1.421**, cap 16k **8.73** (vs 9.10 at session start), all repro, cap == eager bitwise, errors unchanged.

### e2e (canonical command, `./run_s1b_e2e.sh new|old` -> `logs/s1b_e2e_{new,old}.log`, GPU 3 alone under the lock)
| system | old (session start) | new (CPR=1, `s1b_e2e_new_cpr1.log`) | **new (CPR=2, final)** | fairchem |
|---|---|---|---|---|
| 16k predict / steady after nbr change | 52.10 / 51.98 | 51.05 / 51.11 | **50.82 / 50.75** | 121.9-122.5 |
| 2k predict / steady | 9.73 / 9.73 | 9.63 / 9.49 | **9.43 / 9.35** | 22.8-23.8 |
Forces rel diff vs fairchem unchanged (16k 1.05e-3, 2k 8.3e-4). Note: e2e "forces bitwise reproducible: False" is printed for
EVERY fused e2e run in all worktrees' logs (pre-existing, outside the edge block; the block itself is bitwise repro).

Pitfall found: `cp.async ... L2::cache_hint` (policy in a uniform register) inside a divergent-looking `if (has2)`
-> **illegal instruction** (LDGSTS with desc[UR]). Fix: issue it unconditionally (nd1 = nd0 when the warp has one run). It came back with the U2 code (LDGSTS.BYPASS of
cpz16): ptxas CSEs the per-asm `createpolicy` into a uniform register computed on a path not every warp takes.
Partial fix (now in the file): both policies created ONCE at kernel entry (`asm volatile createpolicy` -> POL_EF / POL_EL)
and passed as `"l"` operands (helpers are macros `ld32(p)` -> `ld32_(p, POL_EL)` etc.). It is NOT enough: the failing
SASS pattern is `LDGSTS [Rx+UR0+..], desc[UR1][..]` (uniform smem base + odd uniform desc register = ptxas bug?) and it
reappears whenever register allocation changes (DDS=1). `_lib()` now cuobjdump-checks every new build and raises a clear
RuntimeError on that pattern instead of producing a kernel that dies with "illegal instruction".

S0 profile (16k, per call): fp16 GEMMs 68 + 30 + 5.5 us (write bound, ~465 MB Wt), dOut->fp16 copies 3 x 17.6 us,
ct SIMT sgemm 46 us, dDinv zeros (188 MB) 25.6 us.

## Files (s1b worktree, untracked)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/split_s1_mma.py` — S1 (signature unchanged). New knobs: S1M_CPW2 (1), S1M_S0P (1),
  S1M_GRR (1), S1M_GKEEP (1), CPR default 2 with DHP (S1M_CPR overrides), S1M_U2 (0), S1M_DDS (0; 1 = extra SMEM, 2 = ring),
  S1M_ZPOL (1), S1M_WPOL (1), ABL bits 128 / 256 (timing ablations). New helper `_s0_wt_lb_pad_p` (Triton `s0p` kernel; needs triton).
  Build-time SASS check (cuobjdump) for the LDGSTS ptxas bug. Copies: `split_s1_mma_s1b_start.py`, `_s1b_best_1.51.py`,
  `_s1b_best_1.38.py`, `_s1b_best_1.37.py`, `_s1b_best_1.28.py` (= current).
* `benchmarks/uma_fused/test_split_bwd.py` = kern worktree's version (`--s1 mma`); old copy `test_split_bwd_pre_s1b.py`.
* `benchmarks/uma_fused/bench_kern_stages.py`: also prints S0 alone for `--stage s1`.
* `run_s1b_verify.sh`, `run_s1b_lib.sh new|old`, `run_s1b_e2e.sh new|old`; logs `logs/s1b_*.log`.

## Wiring for the coordinator
Only `split_s1_mma.py` changed (drop-in; same DHP wiring in `fused_block_split.py` as NOTES_KERN). It now imports triton lazily
for S0 (S1M_S0P=0 restores the cuBLAS-copies path). No contract change.

## Next steps (for a successor)
1. The ~1.0 ms target is blocked by the dh stream: ablation without dh stores = 1.07 ms total (S1 + S0), and the 1.63 GB FP16 dh
   write is ~0.37 ms at write bandwidth, re-read by S2 (~1.05 ms). The real lever is S1+S2 fusion (dh stays on chip, CTA-level
   128-edge tiles, W from SMEM/L2) — a new kernel, not S1 tuning.
2. Fewer registers / more warps remains untested properly: NBLK=5 (96 regs) spills AND hits the ptxas LDGSTS bug. Needs P / coef
   in SMEM (rows reordered so m-blocks are contiguous) — estimated -24 regs; uncertain payoff (more warps never helped so far).
3. Folding S0 into S1 (per-tile Wt on chip): S0 GPU is only ~0.13 ms and per-tile recompute would stream ~1 MB of V per tile
   from L2 (~4.6 GB) -> judged not worth it.
4. ptxas LDGSTS pattern `[R+UR0], desc[UR1]` -> illegal instruction: worth a minimal repro for NVIDIA. Workaround: build with
   `S1M_ZPOL=0 S1M_WPOL=0` (plain cp.async, no desc operand; costs nothing measurable).
