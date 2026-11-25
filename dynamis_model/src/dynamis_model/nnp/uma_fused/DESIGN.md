# Fused UMA-s edge-block kernel (sm100, CuTe DSL) — design notes

Goal: replace fairchem's umas_fast_gpu edge-wise block (gather → rotate →
conv1 → gate → conv2 → rotate back → scatter, plus its backward) with one
persistent kernel per direction in which the per-edge intermediates
([E, 9, 2C], radial [E, 12C], conv buffers) never touch DRAM.

Target: B200/GB200 only. Model: UMA-s (lmax = mmax = 2, C = H = 128, 4 layers).
Numerics: TF32-class precision, bitwise reproducible (no atomics).

## Measured facts (CH4 16k atoms, E = 580k edges, GB200)

| item | value |
|---|---|
| fairchem fast-path edge block, per layer, TF32, compiled | fwd 8.7 ms, fwd+bwd 21.7 ms |
| same, eager | fwd 17.5 ms, fwd+bwd 48.3 ms |
| whole model, TF32 + compile | 121 ms per energy+force |
| per-edge, per-layer forward GEMM work | 3.24 MFLOP (conv) + 0.39 (radial last layer) |
| node table [N, 9, C] fp32 | 70 MB (fits the 129 MB L2) |
| radius_graph_pbc_cuda output | deterministic; edges already grouped by target (cell order) |

Reference (`reference.py`) reproduces fairchem's block to 1e-7 (fp32) in all
four layers; captured real inputs via `benchmarks/uma_fused/capture_edge_block.py`.

## Operand precision: FP16 storage + fp32 accumulation

TF32 and FP16 both carry a 10-bit mantissa; the tensor core rounds TF32
operands to 10 bits anyway. On real data (`benchmarks/uma_fused/precision_check.py`)
block-output error vs fp64 is identical:

| layer | TF32 | FP16 operands | BF16 operands |
|---|---|---|---|
| 0 | 1.71e-4 | 1.71e-4 | 1.35e-3 |
| 1 | 2.88e-4 | 2.88e-4 | 2.09e-3 |
| 2 | 3.45e-4 | 3.44e-4 | 2.63e-3 |
| 3 | 1.31e-4 | 1.31e-4 | 1.04e-3 |

Max |activation| 1.5e3, max |weight| 22 (FP16 max 65504). FP16 halves on-chip
storage and doubles MMA rate; with fp32 operands the m=1 chain does not fit
on chip (z [128 x 512] fp32 = 256 KB > 228 KB SMEM, or all 512 TMEM columns).
A runtime overflow guard (inf/NaN flag in the epilogue) is required.

## Per-tile dataflow (forward), 128 target-sorted edges per CTA

Chains are independent per m because conv1/conv2 are block-diagonal in m and
the gate only needs the m=0 gating scalars:

| step | GEMM (K → N) | notes |
|---|---|---|
| m0 gate part | 768 → 256 | sigmoid; gate kept on chip (SMEM fp16, 64 KB) |
| m0 | 768 → 384, gate/SiLU, 384 → 384 | |
| m1 | 1024 → 512, gate, 512 → 512 | largest chain |
| m2 | 512 → 256, gate, 256 → 256 | |

* A operands are produced on chip by producer warps: gather x[src], x[tgt]
  from the L2-resident node table, block-diagonal Wigner rotation, L→M
  permute, radial scale, FP16 convert → SMEM (K-outer, generated once).
* conv1 accumulates in TMEM; transform warps apply the gate, convert to FP16
  and write z back into TMEM (in place, FlashAttention-4 style);
  conv2 is a TS-MMA reading z from TMEM.
* Epilogue warps: inverse rotation (35 MACs per edge per channel, CUDA cores)
  × envelope, then a deterministic segmented sum over the tile's targets;
  tile-boundary targets go to a small partials buffer reduced in fixed order.

TMEM (512 cols, m1 chain): conv1 acc [128 x 512] fp32 = all 512 cols →
in-place FP16 z in cols [0, 256) → conv2 acc N=256 in cols [256, 512), two passes.

## Status of the building blocks

`cute_chain.py`: conv1 (SS-MMA) → gate → z in TMEM → conv2 (TS-MMA), verified
(rel err 2.8e-5 vs torch with identical FP16 rounding of z, i.e. FP16 rounding level).
Full m=1 shapes (E = 580k): 1.71 ms, 534 TFLOP/s — serialized prototype.
Measured cost split: conv1 pass (K=1024, N=256) ≈ 0.56 ms, conv2 pass ≈ 0.36 ms,
fixed per-tile overhead ≈ 0.55 ms. Everything that dominates is removed by
the final structure:

1. A produced on chip (no 2.4 GB DRAM read of A), K-outer single pass.
2. Persistent CTAs with warp specialization (TMA / MMA / transform+epilogue)
   so MMA overlaps the epilogue across tiles.
3. 2-CTA MMA (M = 256, weight tiles multicast) to halve L2 weight traffic.

### `cute_m1_fused.py`: m=1 chain with A produced on chip (2026-11-23)

Warp roles: 0-3 gate/epilogue, 4-7 and 8-11 A producers (even/odd k-tiles,
lane = edge, A written to TMEM with tcgen05.st), 12 TMA+MMA (TS-MMA).
W1 columns are permuted so one 64-K tile = rows (M3, M5) or (M4, M6) of one
32-channel chunk, which share x rows and the radial block (halves gathers).
Real data, E = 580k: rel err 3.2e-5 vs same-rounding reference, 4.4e-4 vs fp64.

| version | time |
|---|---|
| A from DRAM via TMA (`cute_chain.py`) | 1.71 ms |
| on-chip A, scalar loads | 5.63 ms |
| + vectorized loads | 5.29 ms |
| + row pairing (W column permutation) | 3.43 ms |
| + warp-specialized, 2 producer warpgroups | 3.03 ms |
| probe: no x gather | 2.04 ms |
| probe: no gather, no radial load | 1.60 ms |

FP16 node table was slower (3.81 ms) and slightly less accurate: not used.

Next (in order): K-outer single pass (A ring in SMEM, SS-MMA; full N=512
accumulator in TMEM; z converted in place) — halves gather and radial;
persistent CTAs; then m0/m2 chains, on-chip gate, inverse-rotation +
segmented-reduce epilogue (removes the 2.4 GB gate/output traffic of this
prototype), fused radial MLP, 2-CTA MMA.

### `cute_m1_kouter.py`: K-outer single pass, persistent, clustered (current best)

A ring in SMEM (SS-MMA, conv1 N = 512 at once, TMEM cols [0,512)), z converted
in place, conv2 TS-MMA into cols [256,512). Persistent CTAs, 2-CTA clusters with
TMA multicast of W/V, dedicated TMA warp (13) and MMA warp (12), W/V staged in
K=16 slices (4 stages), two producer warpgroups (thread = edge), x and radial
stored FP16 (error vs fp64 5.2e-4, same order as FP16 operands alone).

Full m1 chain, E = 580k (probe bitmask: 1 no gather, 2 no radial, 4 no gate
load, 8 no output store):

| variant | time |
|---|---|
| full prototype (reads gate G, writes [E,512] out) | 2.37 ms |
| probe 12: gather + radial, no G load / out store (≈ final form) | **0.96 ms** |
| probe 15: MMA structure only | 0.56 ms (≈ 1620 TFLOP/s, ~70% FP16 peak) |

Lessons (measured):
* TMA issue and MMA issue must be different warps; otherwise each stage reuse
  waits for MMA completion and drains the tensor pipe (0.90 → 0.56 ms).
* SMEM footprint matters for the gather: SMEM and L1 share 256 KB/SM; going
  224 → 160 KB SMEM sped the producer up (2.74 → 2.39 ms).
* Thread-per-edge producer with 16B vector loads beat warp-per-edge /
  lane-per-channel variants (3.4–4.5 ms).
* Weight multicast (2-CTA clusters) gave little by itself (2.28 → 2.22 ms).
* FP16 x / FP16 radial cut bytes: 2.94 → 2.74 → 2.28 ms.

## Next: full forward block in one kernel (design)

Per tile, chains in order m0 → m2 → m1 sharing the gate:
* gate = sigmoid(conv1_m0[:, :256]) is needed by all chains; keep it in the
  registers of the 4 transform warps (128 packed half2 per thread) with
  setmaxnreg rebalancing (transform 192, producers 128, TMA/MMA 56), or in
  TMEM (128 cols) if m1 conv1 is split into two N halves.
* TMEM timeline (512 cols): m0 gate N=256 → m0 s0 N=384 → z0 in place
  (192 cols) → m0 conv2 N=192 x2 → m2 conv1 N=256 → z2 (128) → conv2 N=256
  → m1 conv1 N=512 (all cols if gate in registers) → z1 (256) → conv2 N=256 x2.
* producers generate A0 (rows M0..M2: l=0,1,2 → all 9 x rows), A2, A1 from
  the same per-edge x rows; one gather of all 9 rows per edge ideally.
* epilogue warps: per conv2 output block, inverse-rotate the contributions of
  its M rows (Dinv^T columns) and accumulate a per-tile node accumulator
  (targets are contiguous: ~4 nodes per tile); boundary nodes → partials
  buffer + fixed-order fix-up kernel (deterministic, no atomics).

### Epilogue: inverse rotation + node reduction

Implemented in `cute_m1_kouter.py` (`seg_epi=True`): warp-segmented inclusive
scans with shuffles; segment tail lanes write per-warp-segment partials
P[wseg, 9, C] (fixed positions, no atomics), host CSR-sums partials per node.
Correct (node messages 2.9e-5 vs same-rounding reference, 6.9e-4 vs fp64) but
slow: 8.8 ms for the m1 chain (5.5 ms without the gate load) — ~10k shuffles
per thread per tile plus latency-bound global read-modify-write of P between
passes, while the epilogue warps hold the accumulator and stall the MMA.
(Note: ballot + clz + lanemask_le gave wrong segment starts here; the
shuffle prefix-max formulation is used.)

Planned replacement — do the reduction on the tensor cores:

    Y[(slot, i), c] += sum_e A_R[(slot, i), e] * G_R[e, c]   for every M-row R
    A_R[(slot(e), i), e] = Dinv_env[e, i, Lrow(R)]  (one nonzero per column)

* Tiles are cut at node boundaries (whole target segments, <= 14 targets per
  128-edge tile so 9 x 14 <= 128 rows): no cross-tile partials at all, node
  outputs are written once, deterministic (fixed MMA reduction order).
* G_R (conv2 output rows, edges on TMEM lanes) goes TMEM → regs → SMEM as the
  K-major B operand; A_R is built by the edge threads (9 coefficients each).
* Accumulator [128 (slot,i) x 128 ch] fp32 = 128 TMEM cols, kept for the whole
  tile across all chains; requires conv2 passes of N=128 to leave room.
* Extra work: 9 x 128^3 x 2 = 38 MFLOP per tile (~9% of the conv work).

### `cute_m1_tc.py`: tensor-core rotate + reduce (implemented, 2026-11-23)

Node-aligned tiles built on the host (`node_tiles()` in
`benchmarks/uma_fused/test_cute_m1_tc.py`: whole target segments, <= 14 per
tile, padded to 128 edges; 84% fill on CH4 16k). conv2 runs N=128 per M-row;
epilogue warps write B = G^T and the sparse coefficient column A (column zeroed
once per tile, only the <= 2 nonzero 16-row chunks rewritten per M-row) to SMEM
(MN-major), MMA warp accumulates Y in TMEM cols [384,512), Y written straight
to node outputs.

| m1 chain, E = 580k | time |
|---|---|
| + TC reduction, dense 128-select A build | 3.11 ms (no gate load) |
| + sparse A-chunk writes | **1.07 ms** (no gate load) |
| same, reading the prototype gate G from DRAM | 3.45 ms |

Node messages: 3.0e-4 vs same-rounding fp32 reference (G and Dinv rounded to
FP16 in the reduction MMA), 8.0e-4 vs fp64; bitwise reproducible run-to-run.
The reduction adds only ~0.1 ms over the chain without any output (0.96 ms).
The DRAM gate load (prototype artifact, on-chip in the final kernel) is
latency-bound in the epilogue warps' serial path (~2.4 ms); prefetching one
sub-tile ahead did not help.

Projection (not measured): m1 is 48% of the block's conv FLOPs → full forward
block ≈ 2.2 ms + gate GEMM vs fairchem 8.7 ms (compiled, TF32).

m2 chain added to the same kernel (2026-11-23, 04:00 UTC): producers emit 8
more k-tiles (rows M7/M8, l=2 x rows, radial block 5), W2 is zero-padded to
[512, 512] so it reuses the W ring/TMA/pipeline and the MMA uses only N-block 0
(`(1,1)` view of the B fragment) into TMEM cols [0,256) — Y in [384,512) keeps
accumulating; 2 more conv2 + reduction passes.

| m1 + m2 chains, E = 580k | time |
|---|---|
| no gate load (≈ final form) | **1.73 ms** |
| with prototype gate loads from DRAM | 5.61 ms |

Node messages (m1 + m2 rows): 3.2e-4 vs same-rounding reference, 1.0e-3 vs
fp64; bitwise reproducible. m1 + m2 = 60% of the block's conv FLOPs.

Remaining for the forward block:
1. m0 chain + on-chip gate. The gate (sigmoid of conv1_m0[:, :256]) is needed
   by every chain but m1 conv1 needs all 512 TMEM cols and SMEM is at 208 KB.
   Plan: m0 gate GEMM first → gate kept in the transform warps' registers
   (128 packed half2 / thread; rebalance with setmaxnreg), or split m1 conv1
   into two N halves so 128 TMEM cols can hold the FP16 gate.
2. Gather once per edge for all chains (m2 re-reads x rows 4..8 already read
   for m1's l=2 tiles; m0 needs rows 0, 2, 6).
3. Overlap: the 4 epilogue warps serialize transform + reductions per tile;
   split into separate transform / reduction warp groups.

## `cute_block_fwd.py`: full forward block (all three chains) — 2026-11-23

Single persistent kernel, 16 warps (4 warpgroups, setmaxnreg 192 / 144 / 144 / 32):
gate GEMM (A0 x W0[:256]) → sigmoid kept in transform-warp registers (FP16) →
m1 (conv1 N=512, gate, conv2 4 rows, 4 TC reductions) → m2 (2 rows) →
m0 s0 GEMM (N=256 block into [0,256) + N=128 block via a second tiled MMA on a
re-viewed W SMEM tile into [256,384)) → SiLU/gate → conv2 + bias c0 (3 rows) →
Y → node messages. Biases staged in SMEM. Producers emit A0 twice per tile.
Test: `benchmarks/uma_fused/test_block_fwd.py` (compares with fairchem's captured
Edgewise output and the fp64 reference; `--timeline` prints per-phase clock64
stamps of CTA 0).

Correctness (CH4 16k, layer 1, E = 580k): node messages 4.2e-4 vs fp64 and vs
fairchem fp32 (fairchem fp32 vs fp64: 4.9e-7); bitwise reproducible.

| version (full size, layer 1) | fwd time |
|---|---|
| fairchem umas_fast_gpu, TF32, torch.compile | 8.70 ms |
| first working version | 12.1 ms |
| + 32-wide producers, Wigner rows preloaded, setmaxnreg, biases in SMEM | 10.2 ms |
| + hardware tanh for sigmoid / SiLU (was exp + divide: 42 µs/tile) | 8.70 ms |
| + stage counts W/A/V = 3/2/8 | 8.08 ms |
| + MMA issues conv2(R+1) before reduction(R) (overlaps the epilogue) | 7.95 ms |
| + stage counts W/A/V = 2/3/6 (deeper A ring) | 7.88 ms |
| + bin-packed node tiles (fill 84% → 97%, 5388 → 4662 tiles) | 7.40 ms |
| + one more V stage (2/3/7) | 7.33 ms |
| + transposed reduction (Y^T = G^T coef^T, N = 64; <= 7 targets/tile) frees 16 KB SMEM → V stages 11 | 7.02 ms |
| + stage counts W/A/V = 3/3/7 | 6.89 ms |
| + no clusters (CLUSTER = 1: packed tiles differ, lockstep cost > multicast gain) | 6.81 ms |
| + locality-preserving packing (graph order, look-ahead window 32, fill 94%) | **6.74 ms** |

Final per-tile timeline (6.71 ms run, CTA 0, ≈ 207 µs/tile, ~33 tiles/CTA):
gate conv1 21 | gate transform 13 | m1 conv1 27 | m1 z 13 | m1 4 rows 31 |
m2 conv1 17 | m2 z 9 | m2 2 rows 9 | s0 conv1 30 | s0 z 21 | m0 3 rows 13 | Y 5 µs.
The four conv1 phases (~95 µs, 46%) remain the largest item → producing A0 once,
deeper A ring (needs SMEM: 2-CTA MMA halves B per CTA) and an independent
transform warpgroup are the next levers.

Repeatability: three back-to-back runs 6.740 / 6.750 / 6.741 ms.

Final (2026-11-23 05:52 UTC): 6.74 ms kernel / 6.80–6.83 ms per
`FusedEdgeBlockFwd` call on all 4 layers vs fairchem compiled 8.72 ms → **1.29x**;
errors vs fairchem 2.4–4.9e-4; bitwise reproducible. Packing windows: 16 → 6.84,
32 → 6.74, 64 → 6.77, 256 → 6.88 ms; global largest-first packing (97% fill) 6.81 ms.

fairchem baseline re-measured in the same job: compiled fwd 8.72 ms,
compiled fwd+bwd 21.5 ms → fused forward (7.02 ms) is 1.24x faster, bitwise
reproducible. The reduction is now Y^T[c, (slot,i)] (TMEM [448,512), lane =
channel) with G^T as the MN-major A operand and the sparse coefficient
columns as a 64-row B operand (16 KB). Tile packing (`node_tiles_packed`, `--pack`): whole target
segments, largest first then the largest that still fits (<= 14 per tile);
node order inside tiles is irrelevant to correctness.

Tried and rejected: x prefetch one k-tile ahead in producers (register
pressure, 8.58 ms); more W stages at the expense of A or V (8.3–8.5 ms).
All four layers validated at full size against fairchem (2.4–4.9e-4).

Lessons:
* Helpers called inside dynamic loops must not capture staged values (DSL
  error) and must *return* every mutated pipeline participant / tiled MMA so
  the caller rebinds it; otherwise the loop does not carry their state and the
  kernel deadlocks from the second tile on (single-tile tests pass!).
* Per-element FP16 writes into register arrays and accurate exp/divide in the
  serial epilogue path were very expensive; use vector copies and MUFU tanh.
* Lazy per-k-tile loads (Wigner) and 16-wide chunks made producers slower
  (more latency rounds); preload per tile and keep 32-wide.

Per-tile timeline (7.95 ms version, CTA 0, ≈ 220 µs/tile, 36 tiles per CTA):
gate conv1 26 µs | gate transform 11 | m1 conv1 29 | m1 z 14 | m1 4 rows 32 |
m2 conv1 12 | m2 z 13 | m2 2 rows 10 | s0 conv1 32 | s0 z 22 | m0 3 rows 17 | Y 3.
conv1 phases (~100 µs) are limited by how far the producers can run ahead
(A ring depth; more A stages helped, more W stages did not); everything is
serialized through the 4 epilogue warps and the single conv1/conv2
accumulator. SMEM (~220 KB) is the binding constraint for all ring depths. Next steps (in order):
1. overlap: second transform/epilogue warpgroup (transforms vs reduction
   operands) and double-buffered conv2 accumulators where TMEM allows (m0, m2);
2. producers: deeper A ring / x prefetch one k-tile ahead; generate A0 once;
3. drop the zero-padding waste in WG / W2 / WS TMA loads (≈ 0.9 MB/tile);
4. 2-CTA MMA (M = 256) to halve weight traffic per edge.

### Library entry point

Bug fixed 2026-11-23: cute.compile specialises on the (static) tensor shapes, so the
single cached kernel gave garbage (rel err 0.93) on a graph with a different edge count.
FusedEdgeBlockFwd now caches compiled kernels per argument-shape key (verified 2k -> 16k
-> 2k, 4.2e-4 each). Any future wrapper (backward) must do the same, or mark layouts dynamic.

`fused_block.py`: `FusedEdgeBlockFwd(EdgeBlockWeights.from_edgewise(ew))`,
`prepare_graph(edge_index, wigner, wigner_inv_env, radial)` (host tile packing,
0.39 s for 580k edges — must move to the GPU graph builder for MD) and
`__call__(x, ...)` → node messages. Checked on layer 2: 4.9e-4 vs fairchem,
7.47 ms per call.

### Small partitions (CH4 2k atoms, E = 80k, layer 1)

fused 1.04 ms vs fairchem compiled 1.29 ms (1.25x), correct (4.2e-4), reproducible.
Only 668 tiles (~4.5 per CTA): with ~207 µs of serial latency per tile the
time is bounded by tile latency, not throughput. For small per-GPU partitions
in distributed MD the priority is shortening the per-tile serial chain
(overlapping phases, splitting work of one tile across more warps / smaller
tiles), not just throughput. Check: 74 CTAs → 1.76 ms (≈195 µs/tile),
148 CTAs → 1.03 ms (≈205 µs/tile): per-tile time is constant, i.e. latency-bound.
Global largest-first packing on 2k: 632 tiles (99% fill) 1.05 ms vs local packing 668 tiles 1.04 ms.

## Forward roofline vs measurement (2026-11-23, job 236745)

Probe bits in cute_block_fwd (test_block_fwd.py --probe N), CH4 16k, layer 1:
1 = producers write constants (no x gathers / radial / rotation math), 2 = no gate/activation
transforms, 4 = no reduction SMEM writes, 8 = no x gathers only, 32 = no radial loads only,
64 = no MMAs (pipelines intact). (16 = guarded SMEM stores: invalid -- the compiler sinks the
producer math into the guarded branch.)

| probe | ms | probe | ms |
|---|---|---|---|
| 0 (full) | 6.65 | 1 | 3.47 |
| 2 | 6.13 | 4 | 6.15 |
| 8 (no x) | 5.42 | 32 (no radial) | 5.18 |
| 40 (no x, no radial; math + SMEM stores kept) | 3.52 | 7 (MMA skeleton) | 2.57 |

With radial in the tile-blocked interleave (`R_ILV=1`, coalesced): full 6.26 ms, and
70 (producers + pipelines, no MMA / transforms / reduction) 4.14 ms, 71 (TMA weight
stream + pipeline handshakes only) 2.07 ms, 64 (all but MMA) 5.60 ms; MMA skeleton with
2-CTA weight multicast 2.15 ms (vs 2.57), but the full kernel with CLUSTER=2 is slower
(6.39 ms: cluster lockstep).

Roofline (per layer, 16k):
* tensor-core math ~2.1 TFLOP (3.4 MFLOP/edge incl. reduction, 93 % fill) -> ~0.95 ms;
* DRAM: radial 1.8 GB + D/Dinv 0.4 GB + x/out < 0.1 GB -> ~0.35 ms;
* the term missing from the first estimate: weights are re-streamed from L2 for every
  128-edge tile, 4.1 MB/tile (21 % of it W padding) x 4842 tiles ~ 20 GB -> ~2 ms at the
  ~10 TB/s L2->SMEM rate seen in probe 71;
* producers (gather x rows + radial + rotation on CUDA cores): ~4.1 ms on their own, all
  load latency (the math and SMEM stores cost ~0: probe 40 ~ probe 1). x gathers ~1.2 ms,
  radial ~1.5 ms (row layout) / ~1.1 ms (interleaved). Only 8 producer warps, 128 registers
  each (512 threads -> ptxas cap 65536/512; `.reqntid 384` gives 168, 256 gives 208, and
  the code still spills at 208), so few loads are in flight; SMEM (~224 KB used, L1 left
  ~32 KB) leaves no room for async staging.
So the measured 6.3 ms = producer-bound ~4.1 ms + ~2 ms not overlapped (MMA / weight stream /
transforms wait on the single TMEM-resident tile). Even perfectly overlapped, this design
stops at ~4 ms; ~1 ms needs (a) producers off the critical path and (b) less weight traffic.

What would close the gap (in order of expected gain):
1. Producers: more loads in flight without registers -- cp.async / TMA gather4 of x rows
   and TMA of interleaved radial chunks into SMEM rings (needs SMEM: see 3), or 2x the
   producer threads per edge. Avoid producing A0 twice (gate and s0 passes: 24 of 48
   k-tiles), which needs gate+s0 = 640 accumulator columns per edge -> 64-edge tiles with
   the verified M=64 two-accumulators-per-column trick.
2. Weight stream: 2-CTA MMA (cta_group::2, M=256: each SM loads half of B) or multicast,
   and drop the W padding (gate / m2 weights are 256 rows padded to 512; ~16 % of bytes).
3. Overlap: two tiles in flight (M=64 trick) so one tile's epilogue/handshakes hide behind
   the other's MMAs; frees the per-phase MMA drains (~1 ms of the skeleton).

### Forward optimisation round 1 (2026-11-23, job 236745)

| change | 16k fwd |
|---|---|
| baseline (setmaxnreg fixed) | 6.65 ms |
| radial in tile-blocked interleave (coalesced producer loads; `R_ILV=1` in the tests -- the library / backward still pack radial row-major) | 6.26 |
| radial prefetch kept in FP16 (fewer registers) | 6.22 |
| one x load for the two M-rows of an l-block pair (rows_vec2) | 6.13 |
| W padding removed (gate / m2 weights: two K slabs per 512 x 16 stage) | 6.18 (no gain) |
| unified W/V TMA ring (4 x 16 KB stages; V stages K = 64): skeleton 2.14 -> 1.78, producers alone 3.75 -> 3.59 | 6.19 (no gain) |

Per-tile timeline (us, MMA side; full / skeleton probe 71): gate c1 21/6, m1 c1 38/25,
m1 rows 41/9, m2 c1 9/4, m2 rows 20/2, s0 c1 29/15, m0 rows 32/5 -> ~190 / ~66.
Producers alone ~109 us/tile, weight stream ~54, epilogue transforms + reductions ~77: the
full tile is close to their SUM, not their max. Why they do not overlap:
* TMEM: m1 conv1 needs all 512 columns, so the next chain's / next tile's MMAs wait for the
  epilogue to give TMEM back (1-stage acc pipeline);
* SMEM: the A ring buffers only 3 k-tiles per producer group, so while the epilogue works
  the producers run at most 3 k-tiles ahead and then block.
Weight-stream depth / padding / ring merging do not move the full kernel because of this.

=> The ~1 ms roofline is unreachable with one 128-edge tile in flight per SM. Needed: work
from two units in flight -- (a) 2-CTA MMA (cta_group::2): per-SM weight bytes halve and
the W ring shrinks, freeing SMEM for a deeper A ring; (b) intra-tile overlap: issue the
next chain's conv1 as soon as the previous chain's last conv2 has been issued (in-order
tcgen05 execution keeps the TMEM reuse safe; needs explicit per-region barriers instead of
the 1-stage acc pipeline): m2 c1 || m1 reductions, next tile's gate c1 || m0 reductions
(~30 us/tile); (c) producers fed by async copies (TMA for interleaved radial, gather4 / cp.async
for x rows) into the SMEM freed by (a). Estimated ~3 ms with (a)+(b), ~2 ms with (c).

### 2-CTA prototype (2026-11-23, job 236785): all three building blocks work

`benchmarks/uma_fused/probe_2cta.py` (cluster 2x1, M = 256 = 2 x 128 edges):
1. cta_group::2 SS MMA with a THREAD-PRODUCED A (each CTA writes its 128 rows; PipelineAsyncUmma
   with the 2-CTA cta_layout_vmnk: producer group = 2 x 128 threads arrive on the leader's
   barrier, the leader's release multicasts to both empty barriers) + B by 2SM TMA
   (CopyBulkTensorTileG2SMulticastOp(CtaGroup.TWO), tx_count = 2 x per-CTA bytes): exact.
2. cta_group::2 TS MMA with A = FP16 z written in place into TMEM by both CTAs' epilogues
   (same St32x32b packing as cute_block_fwd) and B2 through the same TMA ring: exact.
3. cta_group::1 MMAs issued by each CTA's own MMA warp in the same kernel, on TMEM from the
   2-CTA allocation (tcgen05.alloc cta_group::2): exact. CTA v holds rows [128 v, 128 v + 128)
   of A and the N-half v of every B tile.
Notes: TmemAllocator(is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=...); pass the column
count to tmem.free(ptr, n); acc consumers release with elect_one (group = 2 CTAs x 4 warps).
=> 2-CTA forward plan: conv1 / conv2 as cta_group::2 MMAs issued by the leader (per-SM weight
bytes and W-ring SMEM halve), node reduction stays per CTA (cta_group::1), producers and
epilogues unchanged per CTA; "Y free" for the leader's m1 conv1 = a 2-CTA async pipeline fed
by both epilogues.

### Forward optimisation round 2: the MMA warp is the critical path (2026-11-23, job 236785)

Per-role wait accounting (probe 128: clock64 around every pipeline wait, CTA 0, one lane per
role; `test_block_fwd.py --probe 128`), 16k, ~6.2 ms launch:
  MMA warp waits: producers' A 0.15-0.28 ms, W 0.5-0.9, acc free (conv1) 0.2-0.4, acc free
  (conv2) 0.9-1.0, ab3 0.25-0.3, V 0.05-0.07  -> ~2.5 ms of waiting, ~3.7 ms "busy".
  epilogue waits 3-4 ms, producers wait for A slots ~2.4-3.2 ms.
=> producers and epilogue are NOT the bottleneck; the single MMA warp is: it issues ~600 MMAs
and ~280 pipeline handshakes per tile, serially. Skeleton (no producer / epilogue work):
1.47 ms without MMAs (handshakes + TMA), 2.63 ms with MMAs; tensor execution itself ~1 ms
(~3.4 MFLOP/edge). Per handshake ~0.2-0.3 us, per MMA issue ~0.1 us.

| change | 16k fwd |
|---|---|
| round 1 end | 6.19 ms |
| W stages K = 32 (W_KB = 32, 2 x 32 KB; V stages K = 128): half the W/V handshakes | 5.79 |
| reduce_row: read the whole conv2 row out of TMEM, release the accumulator, then write G^T / coef | 5.76 |

Library (fused_block) follows: forward weights now use the two-slab packing (pack2 with W_KB);
autograd fwd+bwd step 16k 21.2 -> 20.5 ms, 2k 3.40 -> 3.29 ms. Final forward: 16k 5.76-5.81 ms
(1.49x fairchem's 8.66), 2k 0.896 ms (1.44x fairchem's 1.29), all layers 2.4-5.1e-4 vs fp64,
bitwise reproducible.

Tried, no gain (kept as notes):
* 2-CTA (cute_block_fwd2.py, generated by benchmarks/uma_fused/tools/gen_fwd2.py; correct):
  6.68 ms (K = 16 stages), 6.23 ms (K = 32). One leader MMA warp issues for both tiles of a
  pair with the same instruction / handshake count per iteration as 1-CTA per tile and the
  same number of iterations per SM, so the per-SM MMA-warp critical path is unchanged; the
  weight-stream halving only shows in the skeleton (1.78 -> 1.42 ms). Pair lockstep costs extra.
* More registers for the control warps (48 -> 80 / 96 / 128): no change (the MMA code spills
  regardless; the spills are not the limit). All warpgroups at 128: 7.45 ms (the epilogue needs
  its 208 -- ptxas DOES honour per-region setmaxnreg budgets).
* Rolled (runtime) k-tile loops in the MMA warp: SASS 802 -> 670 KB, MMA code 138 -> 52 KB,
  5.86 ms (vs 5.77): not instruction-cache bound. (DSL note: a runtime loop must not call
  functions stored on the context object `c` -- "function carried through for"; inline them.)
* Deeper A ring (2-CTA, W 4 / A 4): 6.94 ms.
* One A ring of K = 128 stages (both producer groups fill halves of a stage; half the A
  handshakes): 5.92 ms -- the MMA cannot start a stage until both halves are in.

Where the remaining time is (16k, per tile ~175 us): MMA-warp handshakes + issue ~80 us,
MMA waiting for the epilogue (conv2 rows, conv1) ~40 us, for producers / ab3 ~15 us.
Next levers: (1) fewer handshakes: A k-tiles of K = 128 (SMEM!), W K = 64 stages;
(2) the conv2-row ping-pong with the epilogue (Q is single-buffered: TMEM has no room for a
second 128-column Q while z / Y are live); (3) a second MMA-issuing warp only helps where
TMEM lets two phases be in flight.

### Forward optimisation round 3 (2026-11-24, job 236785)

| change | 16k fwd |
|---|---|
| round 2 end | 5.76 ms |
| reduce_row: acquire the ab3 buffers only after reading Q (not before) | 5.79 (no change) |
| MMA warp issues the NEXT chain's conv1 before the previous chain's last reduction (m1 -> m2, m2 -> s0); in-order tcgen05 keeps the TMEM reuse safe, the reduction only reads SMEM and writes Y | **5.47** |
| same across tiles (next tile's gate conv1 before the last m0 reduction; Y committed one iteration later) | 5.53 (2k: 0.865 vs 0.896) -- not kept |
| W 3 / A 2 stages with the deferral | 5.57 |

Epilogue upper bound: without its transforms + reduction writes (probe 6) the kernel is 4.60 ms,
transforms alone (probe 2) 4.77 ms -> the epilogue work is ~0.9 ms of the critical path.
Two epilogue warpgroups (benchmarks/uma_fused/wip/cute_block_fwd_epi2wg_fixedrace.py; split by
32-column sub-tile parity, 640 threads: epi 0-7, producers 8-15, MMA 16, TMA 17, half the gate
per warpgroup): correct after fixing a race -- the in-place gate/z transform writes z piece sb
into columns [16 sb, 16 sb + 16), i.e. INSIDE sub-tile sb // 2 that the other warpgroup may
still be reading; fixed with a 256-thread named barrier per round of two sub-tiles. But at
640 threads the entry budget is 96 registers, and setmaxnreg can only redistribute within the
CTA (see the rule below): 112/96/48 -> 6.11 ms, 128/96/24 -> 7.31 ms. Not viable; dropped.

**setmaxnreg rule (cost two hangs):** `.inc` only takes registers that other warpgroups of the
SAME CTA released with `.dec` (not the SM's unallocated registers). The budgets must satisfy
sum over warpgroups of 128 x (budget - entry) <= 0, otherwise the increasing warps wait
forever. 512 threads, entry 128: 208/128/48 is exactly balanced (+10240 / -10240);
216/120/64 (+11264 / -10240) hangs; 224/120/48 balanced -> 5.64 ms (producers at 120 slower).

Current best: 16k 5.47-5.49 ms (1.58x fairchem 8.66), autograd fwd+bwd step 2k 3.25 ms.

### Forward round 4 (2026-11-24, job 236859): what bounds the 5.47 ms

* Weight stream = bytes-in-flight / stage round trip. Probe 256 (TMA re-reads one hot weight
  tile): skeleton 1.47 -> 1.48 ms, full 5.47 -> 5.45 ms, i.e. NOT L2-bound. The skeleton time
  matches 64 KB in flight (2 x 32 KB W stages) per ~0.85 us round trip (TMA issue -> data ->
  MMA wait -> MMAs complete -> commit -> TMA reissue) = ~75 GB/s per SM; ~3.4 MB of weights per
  128-edge tile -> ~45 us/tile = the skeleton. Splitting the same bytes into more, smaller stages
  does not help (K = 16 x 4 stages was slower); only more SMEM for the ring, fewer weight bytes
  per SM, or a shorter round trip would.
* 2-CTA again with the current issue order (deferred reductions): 5.67 ms (1-CTA 5.47): per-SM
  weight bytes halve, but the pair lockstep costs more. Dropped for good.
* Paired-row conv2 (two M-rows of m2 / m0 in one N = 256 TS GEMM into the free TMEM after z;
  wip/cute_block_fwd_pairconv2.py, correct): 5.70-5.77 ms -- fewer MMA instructions and acc
  round trips, but the epilogue then gets both rows at once and loses the row-by-row
  conv2(R+1) || epilogue(R) overlap.
* Two epilogue warpgroups: see the setmaxnreg rule above; not viable at 640 threads.

Budget picture per 128-edge tile (~165 us): weight-stream-bound conv1 phases, epilogue-bound
row phases (TMEM can hold only one conv2 row Q while z / Y are live), MMA issue / handshakes in
between; every remaining lever needs SMEM or TMEM that this design does not have.

## Backward (forces)

### Reference and saved activations (2026-11-23, job 236518)

`reference_bwd.py` hand-derives the block backward in the packed m-block form
(dx, dD, dDinv, dradial; weights frozen) and matches torch.autograd to 1e-16
in fp64 (`benchmarks/uma_fused/test_reference_bwd.py`).

The forward kernel can optionally save what the backward needs
(`save_act=True`, `test_block_fwd.py --save`), FP16, tile (packed) edge order:
pre-activations zp [E, 9*H] (incl. bias), sigmoid gate g [E, 2*H], conv2 output
v [E, 9*C] (incl. bias, M-row order). Errors vs fp64: 4.4e-4 / 5.2e-4 / 1.2e-3.
Cost: 6.73 → 7.97 ms. The stores are vectorized (SASS: 320 STG.E.128, the 63
scalar STG.E are the Y readout); the cost is ~5 KB/edge written from the serial
epilogue warps. Still below fairchem's forward alone (8.72 ms).

### Backward part 1: `cute_block_bwd_dz.py` (dOut -> dh), working

    dv_R = sum_i Dinv_env[e,i,Lrow(R)] dOut[tgt,i,:]   producers (CUDA cores, the dual of the
                                                        forward rotation producers)
    dz_m = dv_m . V_m                                   tcgen05 SS, 6 N=256 units per tile
    dzp  = dz * act'(zp);  dgate = (sum_rows dz*zp) * g(1-g)        epilogue (saved zp, g)
    -> dH [E, 256 + 9*128] FP16 = [dgate | dzp M0..M8] = the A operands of da = dh . W

* Warp roles: 0-7 epilogue (two warpgroups, sub-tile parity), 8-11 producers (both A
  rings), 12 MMA, 13 TMA. Units m1a, m1b, m2a, m2b, m0a, m0b alternate TMEM halves
  (2-stage acc pipeline); units of one m-block reuse the A k-tiles (m1's 8 k-tiles = all
  8 A stages). dgate accumulated in fp32 (dG scratch) by the owning thread in a fixed
  order -> deterministic, bitwise reproducible.
* Correct on all layers, 16k and 2k: dzp 5e-4, dgate 0.9-1.1e-3 vs fp64 (FP16 saved zp/g).
* Time (CH4 16k, layer 1): 2.73 ms; 2k: 0.41 ms. Floor without epilogue work 1.21 ms.
  Probe breakdown: zp/g loads fully hidden, dG traffic +0.17 ms, dh stores +0.58 ms alone,
  all together +1.5 ms -> the epilogue is store-bound (~3 TB/s effective writes).
* History: 3.86 (row layout, 4 epi warps) -> 3.66 (edge-interleaved, coalesced) -> 2.96
  (8 epi warps) -> 2.78 (CTRL regs 32 -> 64) -> 2.82 (6 double-buffered units: no gain,
  the epilogue alone is the bound) -> 2.73 (tile-blocked interleave).
* Next: fuse with part 2 so dh never leaves the chip (dh -> SMEM A operand of
  da = dh . W): removes 1.6 GB of writes + reads per layer. dG could live in TMEM if
  part 2's accumulators leave room.

Saved-activation / dh layout (`cute_block_fwd.ilv`): tile-blocked edge interleave
(E/128, ncols/v, 128, v), v = 16 B: per-thread rows (old layout) made every warp access
touch 32 cache lines (LSU-bound, 3.86 ms); a plain (ncols/v, E, v) interleave coalesces
but spreads a tile over ncols/v regions.

### Backward part 2 + node kernels: complete backward (2026-11-23, job 236593)

    cute_block_bwd_da.py   da_m = dh_m . W_m (9 N=256 units, one per M-row, + 1 empty unit;
                           units of an m-block reuse the A k-tiles) -> dA FP16
                           (tile-blocked interleave, 32-byte vectors)
    node_bwd.py (Triton)   one program per (node, 64-channel block), x[n] loaded once, edges of
                           the node as src then as tgt in CSR (stable) order:
                           y = D x (tf32 dot), dy = da * radial, dradial (selection-matrix dot),
                           dD partials (block-diag), dx += D^T dy in registers -> no atomics
                           dDinv: separate per-target-node kernel, <dOut[tgt], v_L> (saved v)

All four gradients (dx, dD, dDinv, dradial) checked vs the fp64 hand backward
(`benchmarks/uma_fused/test_bwd_da.py`), all layers, 16k and 2k: dx 0.9e-3, dD 0.8-1.0e-3,
dradial 1.0-1.2e-3, dDinv 1.0-2.5e-3 (fp16 saved v; ieee dots do not help); bitwise
reproducible.

Timing, layer 1 (ms):

| | fwd+save | bwd 1 (dh) | bwd 2 (da) | node (+dDinv) | total | fairchem fwd+bwd |
|---|---|---|---|---|---|---|
| CH4 16k | 7.80 | 2.74 | 4.63 | 5.20 | 20.4 | 21.48 |
| CH4 2k | 1.21 | 0.42 | 0.68 | 0.88 | 3.20 | 3.17 |

So the complete fused chain is only at parity with fairchem; the forward alone is 1.3x.
Where the time goes (16k):
* Intermediates written per layer: saved zp/g/v ~3 GB, dh 1.6 GB, dG ~0.6 GB, da 2.7 GB,
  dradial 3.6 GB (fp32). Raw write bandwidth on this GB200 is only ~3.8 TB/s (torch fill;
  copy r+w 6.8 TB/s), and the kernels reach far less: da stores alone cost 1.7 ms (part 2:
  2.96 ms when stores hit one L2-resident address, 4.63 ms real).
* Part 2 floor without epilogue 2.69 ms, without dh loads too 1.76 ms (MMA ~0.7 ms of work).
* node kernel: serial per-node edge loops; not bandwidth-bound (dradial stores 0.23 ms),
  edge-list splitting (2-8 programs per node) and stacking 2-8 edges per dot were slower.
* First part-2 version did geometry in the epilogue with per-edge x gathers: 10.2 ms
  (x gathers 3.5 ms, stores ~4 ms).

Autograd entry point (`fused_block.FusedEdgeBlock.apply`, test `benchmarks/uma_fused/
test_autograd.py`): differentiable in x, wigner, wigner_inv_env, radial (weights frozen);
grads vs fp64 autograd through the reference block 0.9-1.5e-3, all grads bitwise
reproducible. Whole fwd+bwd step (layer 2, graph prepared once): 16k 21.51 ms (fairchem
21.48), 2k 3.44 ms (3.17). Two fixes were needed to get there: no zero-fill of the GB-sized
buffers (kernels overwrite them; 30.2 -> 27.5 ms) and node_bwd writing per-edge outputs
straight into the original edge order via perm (the boolean-index unpack cost 6.7 ms;
-> 21.5 ms). Only real-edge rows and block-diagonal entries are written; compare those.

MD-style use (no graph passed; `prepare_topology` caches the tile packing per edge_index
tensor, inputs re-packed every call with index_select + masked_fill): 25.6 ms per fwd+bwd
step at 16k (the remaining ~4 ms is re-packing, mostly radial [E, 1536] -> FP16 gather;
next: let the forward producers read radial / D / Dinv through perm directly).

Tried and dropped (16k): an edge-parallel Triton variant (batched [BE,16,16] dots for y / dD /
D^T dy per edge side, dx via a CSR segment sum) took 8.4-20 ms vs 5.4 ms for node_bwd; the
segment sum alone is fine (0.42 ms for 2.85 GB of FP16 rows = 6.8 TB/s), so per-node loops
are not the problem -- the per-edge small-matrix math in Triton is. (Hoisting the
loop-invariant address math out of node_bwd's edge loop: no change; it uses 249 registers
with 1 warp, i.e. ~8 programs per SM.)
Tried and reverted (neutral): saving v in the tile-blocked interleave too -> fwd+save 7.80 ->
7.71 ms but the dDinv kernel's row reads lose sector efficiency; autograd step 21.55 vs 21.49 ms.
Part-2 W stages 4/6/7: 4.49/4.63/4.54 ms (noise). node_bwd: splitting a node's edge list over
2-8 programs or stacking 2-8 edges per dot were both slower; 64-channel programs with 1 warp
and 3 pipeline stages are best.

### End-to-end in the real model (2026-11-23, job 236655)

`benchmarks/uma_fused/e2e_forces.py`: uma-s-1p2, every block's edge_wise.forward replaced by
the fused block (eager: autograd Function; `--compile`: torch.library custom ops
`dynamis::uma_edge_block[_bwd]`, opaque to torch.compile). CH4 2k, energy + forces per predict:

| | fairchem | fused | |
|---|---|---|---|
| eager (TF32) | 71 ms | 77 ms | CPU/launch bound: GPU only 28 ms |
| torch.compile (TF32) | 23.2-23.6 ms | 29.5-33.3 ms | GPU 17.7 vs 21.0 ms; host gaps noisy |
| CH4 16k, torch.compile | 123.5 ms | 129.2 ms | 0.96x; forces 1.14e-3 rel (fairchem run-to-run 8.4e-4) |
| CH4 16k, eager (TF32) | 277.7 ms | 177.6 ms | **1.56x** (fairchem eager blocks ~48 ms/layer vs 21) |
| CH4 16k, compiled FP32 (Dynamis default) | 408.6 ms | 191.7 ms | **2.13x**; forces 7.5e-4 rel, max 6.7e-3 eV/A |
| CH4 2k, compiled FP32 (Dynamis default) | 66.2 ms | 34.2 ms | **1.93x**; forces 8.6e-4 rel |

In FP32 fairchem is almost reproducible (forces 1-2e-6 run to run), so the ~8e-4 force
difference is the real cost of FP16 operands (TF32 fairchem's own run-to-run noise is
6-8e-4). `e2e_forces.py --compile --no-tf32` reproduces the FP32 rows.
Accuracy reference (eager, same graph): fairchem TF32 vs fairchem FP32 differ by forces
1.45e-3 (2k) / 2.10e-3 (16k) rel, energy 0.53 / 4.7 eV; the fused blocks vs FP32: forces
8.6e-4 / 7.5e-4, energy 0.04 / 0.15 eV -> the fused path is closer to FP32 than fairchem's
TF32 mode (FP16 operands keep a 10-bit mantissa like TF32, and fewer ops run reduced).

So with an eager model the fused blocks already pay off; against fairchem's compiled path
they need the faster backward. Dynamis' UMAModel (dynamis_model/nnp/uma.py) uses fairchem's
"default" settings -- compile=True, tf32=False -- and swaps in its own
`distributed_escnmd_backbone`: the relevant baseline is compiled (FP32 unless TF32 is
turned on), and the integration point is that backbone's edge-wise block (with the per-layer
halo exchange), not fairchem's stock backbone used in e2e_forces.py.

Forces vs fairchem: rel 1.05e-3, max abs 7.5e-3 eV/A (|F| rms 0.84); energy 6e-8 rel.
fairchem itself is NOT reproducible run to run (forces differ by 6.5e-4 rel: atomics); the
fused block is (the remaining non-reproducibility in the fused run comes from the rest of
the model).

GPU breakdown of the compiled predict: fairchem's edge blocks (fwd+bwd) are ~12.7 of 17.7 ms,
so they dominate, but our fused fwd+bwd is the same 12.9 ms (fwd 4.85 = 1.25x faster, bwd
not faster), plus ~2.3 ms glue (per-call input packing: index_select / masked_fill /
radial->FP16, dD reduction) and more host gaps. => no end-to-end win until the backward is
substantially faster; the glue should go too (kernels reading wigner / radial through perm).

Per-call glue after dropping the masked_fill of D / radial padding rows (only Dinv must be
zero: it is the coefficient of the forward reduction and of dv in the backward): ~0.4 ms per
layer at 2k (index_select 0.17, radial->FP16 0.11, dD/dDinv masking 0.07, dD sum 0.04).

Integration pitfalls fixed: kernels compiled once per shape for all layers (_KERNELS);
topology cache shared by all layers with a sync-free identity fast path (torch.equal on
every call synchronised the stream: 1.2 ms per layer); custom-op block ids registered at
construction (registry side effects inside torch.compile tracing are lost).

### Fully fused backward: constraints and candidate plan (for the next session)

Target: backward well below the forward (fairchem bwd ≈ 12.8 ms at 16k; ours now 12.6).
Work per edge is ~2x the forward's GEMMs (dz = dv.V ~ conv2, da = dh.W ~ conv1), i.e.
MMA time ~1.5 ms at 16k -- everything else is data movement we created.

Hard limits per SM: TMEM 128 lanes x 512 fp32 cols, SMEM ~227 KB.
Per 128-edge tile the backward touches: dz (9 x 128 = 1152 cols), da (9 x 256 = 2304 cols),
dh as A operand (1408 K x 128 rows x 2 B = 352 KB) -> nothing fits at once; the order of
units decides what must leave the chip.

1. K-chunked da: the part-1 epilogue produces dh one M-row (K = 128, 32 KB) at a time;
   issue da_m += dh_chunk . W_m[chunk] immediately (double-buffered 64 KB chunk instead of the
   whole dh_m). Needs the da_m accumulator resident for the whole m-block: m2 512, m0 768,
   m1 1024 cols -> exceeds TMEM unless...
2. ...tiles of 64 edges with M = 64 MMAs: a 64-row accumulator uses half the TMEM lanes, so a
   64-edge tile has effectively 1024 columns (two accumulators share columns on lanes 0-63 /
   64-127). Then per m-block: dz units (<= 512) + da_m (<= 1024 split over both lane halves)
   can be co-resident. MMA rate per instruction halves but MMA is not the bottleneck.
   Checked (CuTe DSL 4.8.1, `benchmarks`-free snippet): the M=64 accumulator fragment layout is
   ((16,4),N):((65536,2097152),1), i.e. lanes 0-15 / 32-47 / 64-79 / 96-111 of the TMEM address
   (lane in bits 16+): a second M=64 accumulator fits at lane offset +16 on the same columns.
   Verified on hardware (`benchmarks/uma_fused/probe_m64_tmem.py`): two M=64 MMAs into the same
   128 columns at TMEM address offsets 0 and 16 << 16 both come out exact (max err 1e-5 vs
   torch; the offset-0 control overwrites as expected), and the plain 32x32b (lane = thread)
   load reads them back: lane % 32 < 16 -> accumulator 0 row (lane % 16) + 16 (lane // 32),
   lane % 32 >= 16 -> accumulator 1. So a 64-edge tile has 2 x 512 accumulator columns.
   Tiling: do NOT make 64-edge tiles node-aligned (in-degree mean 36-40, so one node per tile,
   ~60 % fill; the 2k system also has max in-degree 84 > 64 for 111 nodes). The backward does
   not need alignment if both sides' dx go through the deterministic CSR segment sum: use the
   forward's 128-edge node-aligned tiles split into two 64-edge halves (same order as the
   saved activations, same ~93 % fill, no degree limit).
   dgate (needed for dh0, i.e. the m0 block) is final only after all dz rows: do the m0 block
   last; dG accumulates in registers / TMEM spare columns.
3. Geometry in the da epilogue per M-row unit: x[tgt] rows of the <= 7 tile nodes staged in
   SMEM once (16 KB); x[src] rows gathered once per tile per l-block into SMEM (l=2: 5 rows x
   128 ch x 64 edges x 2 B = 80 KB at 64-edge tiles -- this is where the 64-edge tile helps
   again) instead of per unit (3.9x redundant today).
   dradial / dD written per edge (dradial = 1536 floats/edge is the largest output: fold the
   radial-MLP backward in later); dx: D^T dy per edge and side (2 x 2.3 KB/edge FP16) out to
   a CSR segment sum (deterministic) -- the only large per-edge intermediate left (vs dh +
   dG + da + node pass today). (With node-aligned 128-edge tiles the tgt side could instead
   use the forward's reduction MMA with coef = D.)
4. Inputs read through perm in the kernels (wigner / Dinv / radial in original edge order):
   removes the per-call packing glue (~0.4 ms/layer at 2k, ~4 ms at 16k).

Expected: bwd ≈ MMA 1.5 + dradial/dD/src-dx traffic (~4.5 GB, ~1.5 ms) + latency ->
~4-5 ms at 16k (vs 12.6), i.e. fwd+bwd ≈ 11-12 ms vs fairchem 21.5, and the in-model
predict would drop by ~35-40 %.

What a real win needs (next): keep per-edge intermediates on chip.
1. Fuse part 1 + part 2 per tile (dh never leaves the SM): SMEM is the constraint
   (dh_m as A operand: m0 160 KB, m1 128 KB) -> process per m-block: part-1 units of block m
   write dh_m into the A ring of the part-2 GEMM of block m (m2 first: 64 KB).
2. Do y / dradial / dD / dx-tgt in the part-2 epilogue with x[src|tgt] rows staged per tile
   (tgt rows: <= 7 nodes per tile, 16 KB; src rows gathered once per tile, not per unit), the
   tgt-side dx via the forward's reduction MMA (coef = D), only the src-side D^T dy leaves
   the chip (or atomics if determinism is relaxed).
3. dradial: fold the radial-MLP backward in (dradial is 1536 wide per edge; the MLP input is
   much narrower), so it is never written.
4. Saved activations: v only feeds dDinv; dDinv = <dOut[tgt], v_L> could instead be
   accumulated from zp/g with V (one more GEMM) or v kept in fp16 as now.

### setmaxnreg was silently ignored (fixed 2026-11-23)

ptxas: `C7508 'setmaxnreg' ignored; unable to determine register count at entry` unless
the launch has `min_blocks_per_mp=1` (.minnctapersm). Until then every warp ran with
128 registers (forward: ~1.5 KB/thread spills). With it, `setmaxnreg.dec` to a value
above the entry count (512 threads -> 128) is an illegal instruction -> `set_regs()` picks
inc/dec. Forward now 208/128/48 (epilogue/producers/control): 6.74 -> 6.65 ms (16k),
1.03 -> 1.025 ms (2k); control warps need >= 48 (MMA issue code spills at 32).
Check with `ptxas -v` on the CUTE_DSL_KEEP=ptx output.

But ptxas still reports `Used 128 registers` and the regions keep spilling (SASS local
ops: producers ~2200, epilogue ~2400 at 208 or 232 regs) -> ptxas does not give a region
more than the entry count; setmaxnreg only changes the hardware allocation. 448 threads
(entry 146) also compiled at 128 regs and was slower (7.85 ms). Unresolved: why ptxas
caps at 128. The real lever is register pressure: the forward epilogue keeps the
256-value FP16 gate (`rGate`, 128 regs) live across the whole tile, and producers keep 35
Wigner entries + addresses. Candidates: gate staged in SMEM per chain, producers reload D
per k-tile from L1.

## Distributed hooks (later)

Edges grouped by target (free from the radius graph), boundary segments
first so halo exchange overlaps interior tiles; balance_channels correction
deferred to the next layer's node kernel (3-float all-reduce).
