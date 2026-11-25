"""K2h (agent k2) = K2w + conv2 rows split into two N=64 halves that rotate through THREE 64-column TMEM
Q buffers [256, 448) (q pipeline, 3 stages): conv2 of the next half / row runs while the epilogue reads the
previous half (k2w: one 128-col Q, conv2(R+1) could not start before Q(R) was read). V streamed in
(64 out-rows x 128 K) 16 KB stages (K2H_VST stages, default 4 = same 64 KB). A separate "z ready" pipeline
(epilogue -> MMA) gates each phase's conv2 on the epilogue's z TMEM writes (k2w used the Q handshake for it).

K2w (agent k2, 2026-11-24 round 3) = K2t + (env, compile time)
  K2W_WST  (default 4): V weight ring depth (32 KB stages; K2t: 2 -- K2 has no A ring, so SMEM has room)
  K2W_EPI2 (default 1): TWO epilogue warpgroups (warps 0-3 = channels 0-63, warps 4-7 = channels 64-127 of
           every conv2 row / z sub-tile / Y), each fed by its own TMA zp/g ring (K2W_ZST stages of 8 KB);
           setmaxnreg: 2 epi WGs @208, warps 8-11 idle @48, control @48 -> 256*80 - 128*80 - 128*80 = 0.
Same call signature as cute_block_fwd_k2t.block_fwd_host.

Direction B, kernel K2 with zp / g staged into an SMEM ring of 2*K2_ST 8 KB stages by TMA (warp 14,
PipelineTmaAsync; the ilv buffers viewed as [rows, 256] with a (16, 256) box = one 32-column sub-tile
of one 128-edge tile); the epilogue reads them from SMEM. Producer warps 4-11 idle.

Direction B, kernel K2 (prototype): node messages from the SAVED zp / g (contract v2 ilv layout):
z = act(zp) * g recomputed by the epilogue warps (zp / g read from global), conv2 + reduction + node
output as in cute_block_fwd. No producers, no conv1 (the MMA warp keeps only the acc handshakes).
K0 (rotate, benchmarks/uma_fused/probe_k0_rotate.py) + K1 (conv1 GEMMs -> zp, g) produce the inputs.

CuTe DSL (sm100): fused forward of one UMA-s edge-wise block (lmax = mmax = 2).

    node messages[N, 9, C] = scatter_tgt( Dinv_env . conv2( gate( conv1( radial * D . x[src|tgt] ))))

for all three SO(2) m-chains in a single persistent kernel; no per-edge tensor
ever goes to DRAM. Matches dynamis_model.nnp.uma_fused.reference.edge_block_reference
(FP16 operands, fp32 accumulation).

Per 128-edge tile (tiles cut at target-node boundaries on the host, <= 14
targets per tile, padded to 128 edges):

  1. gate GEMM     A0 (K=768) x W0[:256]            -> TMEM [0,256)  -> sigmoid -> registers (FP16)
  2. m=1 conv1     A1 (K=1024) x W1 (N=512)          -> TMEM [0,512)  -> gate -> z1 (FP16, in place)
     m=1 conv2     4 M-rows x (z1 x V1 row block)    -> TMEM [256,384) -> reduction MMA -> Y
  3. m=2 conv1     A2 (K=512) x W2 (N=256)           -> TMEM [0,256)  -> gate -> z2
     m=2 conv2     2 M-rows                          -> reduction -> Y
  4. m=0 conv1     A0 (K=768) x W0[256:640] (N=384)  -> TMEM [0,384)  -> SiLU / gate -> z0
     m=0 conv2     3 M-rows (+ bias c0)              -> reduction -> Y
  5. Y (TMEM [384,512), rows = (slot, i), cols = channels) -> node messages.

Reduction ("inverse rotation + scatter") on tensor cores:
  Y[(slot, i), c] += sum_e Dinv_env[e, i, Lrow(R)] * G_R[e, c]   for every M-row R
with the coefficient matrix and G_R^T written to SMEM (MN-major) by the edge
threads. Deterministic (no atomics), bitwise reproducible.

Warp roles: 0-3 transform/epilogue (lane = edge), 4-7 / 8-11 A producers
(even / odd k-tiles, lane = edge), 12 MMA, 13 TMA. Clusters of 2 CTAs share
(multicast) every weight tile.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.experimental.primitives import nvvm_wrapper as _nvw
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

io_dtype = cutlass.Float16
acc_dtype = cutlass.Float32
TILE_M, TILE_K, TILE_KB = 128, 64, 16
NTHREADS = 512  # 16 warps = 4 warpgroups (warps 14-15 idle; needed for setmaxnreg)
import os as _os0
W_STAGES, A_STAGES, V_STAGES = int(_os0.environ.get('K2W_WST', '2')), 1, 0  # unified W/V ring of W_STAGES x 32 KB; tuned (SMEM ~224 KB)
W_KB = 32  # K per W stage (512 x 32 FP16 = 32 KB): one handshake per 2-4 MMAs instead of 1-2
SUB_COLS = 32
V_KB = 128  # K per V stage (128 x 128 FP16 = 32 KB = one W stage)
Q_COL, Y_COL = 256, 448  # conv2 / 3rd s0 block accumulator, node accumulator Y^T (64 cols)
SAVE_V = False  # contract v2: the backward does not need v
import os as _os
SAVE_LATE = bool(int(_os.environ.get('SAVE_LATE', '0')))  # zp global store after the z TMEM store
K2_ST = int(_os.environ.get('K2_ST', '2'))  # SMEM stages (8 KB) per producer warpgroup
K2_PPF = int(_os.environ.get('K2_PPF', '2'))  # producer register prefetch depth (items)
# consumption order of 32-col sub-tiles per tile: g (8), zp m1 rows M3..M6 (16), m2 (8), m0 (12)
K2T_HOT = bool(int(_os.environ.get('K2T_HOT', '0')))  # probe: TMA stages tile 0's sub-tiles (L2-hot), timing only
K2T_DINVHOT = bool(int(_os.environ.get('K2T_DINVHOT', '0')))  # probe: read tile 0's dinv rows (L1/L2-hot), timing only
K2T_PF = int(_os.environ.get('K2T_PF', '0'))  # TMA-prefetch (to L2) the zp/g of the tile K2T_PF tiles ahead (0: off)
K2_BLOCKED = bool(int(_os.environ.get('K2_BLOCKED', '1')))  # contiguous tile block per CTA (round 2: -0.1..0.17 ms at 16k vs round-robin)
K2T_CP = int(_os.environ.get('K2T_CP', '1'))  # L2 cache hints: 1 = zp/g TMA evict_first, 2 = also V weights evict_last, 3 = only V evict_last
CP_EVICT_FIRST, CP_EVICT_LAST = 0x12F0000000000000, 0x14F0000000000000  # CUTLASS TMA::CacheHintSm90
K2_NOLOAD = bool(int(_os.environ.get('K2_NOLOAD', '0')))
K2_CPASYNC = bool(int(_os.environ.get('K2_CPASYNC', '0')))  # stagers use cp.async (no registers, many loads in flight)
K2_L2PF = bool(int(_os.environ.get('K2_L2PF', '0')))  # L2-prefetch the next tile's zp / g
K2_ALIAS_A = bool(int(_os.environ.get('K2_ALIAS_A', '1')))  # ring aliases the unused A ring (needs K2_ST >= 2)
K2_ITEMS = [(1, cb) for cb in range(8)] + [(0, cb) for cb in range(12, 28)] + [(0, cb) for cb in range(28, 36)] + [(0, cb) for cb in range(12)]
K2_PF = int(_os.environ.get('K2_PF', '2'))  # zp sub-tiles in flight per epilogue thread
SAVE_PROBE = int(_os.environ.get('SAVE_PROBE', '0'))  # 1: zp/g stores to tile 0 (L2-hot), 2: no zp stores, 4: no g stores, 8: no fence in reduce_row (timing only)
NEPI = 2 if int(_os.environ.get('K2W_EPI2', '1')) else 1   # epilogue warpgroups
ZS = int(_os.environ.get('K2W_ZST', '2')) if NEPI == 2 else 2 * K2_ST   # zp/g TMA ring stages per epilogue WG
REGS_IDLE = 48
K2W_Y = int(_os.environ.get('K2W_Y', '0'))  # NEPI 2: 0 = Y sub-tile sb by WG sb, 1 = all Y by WG1
K2W_QB = int(_os.environ.get('K2W_QB', '1'))  # 1: issue all Q tcgen05.ld of a row, ONE wait::ld, release, then convert
K2W_RED = int(_os.environ.get('K2W_RED', '1'))  # reduce-row split (NEPI 2): 0 channel halves of Q/G^T (RACY, see notes), 1 WG0 Q+G^T / WG1 coef, 2 WG0 everything
K2W_DBG = int(_os.environ.get('K2W_DBG', '0'))  # diag bits: 1 sync_warp before ring release, 2 WG0 does all Q, 4 WG0 does all Y
VSTAGES = int(_os.environ.get('K2H_VST', '4'))  # V ring stages of 16 KB (64 x 128)
QBUF = 3
MAX_SLOTS = 7  # 7 targets x 9 rows <= 64 = N of the reduction MMA
CLUSTER = (1, 1, 1)  # no multicast: packed tiles differ, cluster lockstep cost more than it saved
CLN = CLUSTER[0]  # CTAs per cluster (weight multicast group)
MMA_WARP, TMA_WARP = 12, 13
REGS_EPI, REGS_PROD, REGS_CTRL = 208, 128, 48  # per-warpgroup register budgets (setmaxnreg)
REGS_ENTRY = 512 * 128 // NTHREADS  # per-thread registers at kernel entry (needs min_blocks_per_mp=1,
                                    # otherwise ptxas ignores setmaxnreg: C7508)


def set_regs(n):
    """setmaxnreg: .dec must not exceed and .inc must not go below the current count"""
    if n < REGS_ENTRY:
        cute.arch.setmaxregister_decrease(n)
    elif n > REGS_ENTRY:
        cute.arch.setmaxregister_increase(n)

# M-row bookkeeping: (L row of the M-row, l-block rows i it rotates into)
L1_ROWS, L2_ROWS = (1, 2, 3), (4, 5, 6, 7, 8)
M1_ROWS = ((3, L1_ROWS), (7, L2_ROWS), (1, L1_ROWS), (5, L2_ROWS))  # M3..M6
M2_ROWS = ((8, L2_ROWS), (4, L2_ROWS))                              # M7, M8
M0_ROWS = ((0, (0,)), (2, L1_ROWS), (6, L2_ROWS))                   # M0..M2
WIGNER_NEEDED = [(0, (0,)), (2, (1, 2, 3)), (6, (4, 5, 6, 7, 8)),
                 (3, (1, 2, 3)), (1, (1, 2, 3)),
                 (7, (4, 5, 6, 7, 8)), (5, (4, 5, 6, 7, 8)),
                 (8, (4, 5, 6, 7, 8)), (4, (4, 5, 6, 7, 8))]


@cute.struct
class SharedStorage:
    w_mbar: cute.struct.MemRange[cutlass.Int64, VSTAGES * 2]
    q_mbar: cute.struct.MemRange[cutlass.Int64, QBUF * 2]
    zr_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    a0_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    a1_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    z0_mbar: cute.struct.MemRange[cutlass.Int64, ZS * 2]
    z1_mbar: cute.struct.MemRange[cutlass.Int64, ZS * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    ab3_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    y_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def block_fwd_kernel(
    mma: cute.TiledMma, mma128: cute.TiledMma, mma2: cute.TiledMma, mma3: cute.TiledMma,
    tma_wg: cute.CopyAtom, mWG: cute.Tensor,
    tma_w1: cute.CopyAtom, mW1: cute.Tensor,
    tma_w2: cute.CopyAtom, mW2: cute.Tensor,
    tma_ws: cute.CopyAtom, mWS: cute.Tensor,
    tma_v1: cute.CopyAtom, mV1: cute.Tensor,
    tma_v2: cute.CopyAtom, mV2: cute.Tensor,
    tma_v0: cute.CopyAtom, mV0: cute.Tensor,
    mB0: cute.Tensor, mC0: cute.Tensor,
    mX: cute.Tensor, mSrc: cute.Tensor, mTgt: cute.Tensor, mD: cute.Tensor, mR: cute.Tensor,
    mDinv: cute.Tensor, mSlot: cute.Tensor, mTileNodes: cute.Tensor, mNodeOut: cute.Tensor, mDbg: cute.Tensor,
    mCnt: cute.Tensor,
    mSaveZ: cute.Tensor, mSaveG: cute.Tensor, mSaveV: cute.Tensor,
    tma_zt: cute.CopyAtom, mZt: cute.Tensor, tma_gt: cute.CopyAtom, mGt: cute.Tensor,
    w_smem_layout: cute.ComposedLayout, w128_smem_layout: cute.ComposedLayout,
    v_smem_layout: cute.ComposedLayout,
    a_smem_layout: cute.ComposedLayout, z_tmem_layout: cute.ComposedLayout,
    r_smem_layout: cute.ComposedLayout, rb_smem_layout: cute.ComposedLayout, cta_layout_vmnk: cute.Layout,
    probe: cutlass.Constexpr = 0,
    save_act: cutlass.Constexpr = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    cta_rank = cute.arch.block_idx_in_cluster()
    cl_coord = cta_layout_vmnk.get_flat_coord(cta_rank)
    n_mcast = cute.size(cta_layout_vmnk, mode=[1])
    mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cl_coord, mcast_mode=1)

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sW = smem.allocate_tensor(io_dtype, w_smem_layout.outer, 128, w_smem_layout.inner)
    # V tiles share the W ring: same 16 KB stages, viewed with the conv2 B layout
    sV = cute.make_tensor(cute.recast_ptr(cute.recast_ptr(sW.iterator, dtype=io_dtype), v_smem_layout.inner),
                          v_smem_layout.outer)
    if cutlass.const_expr(K2_ALIAS_A):
        # the conv1 A ring is unused in K2: alias it onto the zp / g ring (only its fragment views are built)
        sZ = smem.allocate_tensor(io_dtype, cute.make_layout(NEPI * ZS * 4096), 1024)
        sA = cute.make_tensor(cute.recast_ptr(sZ.iterator, a_smem_layout.inner), a_smem_layout.outer)
    else:
        sA = smem.allocate_tensor(io_dtype, a_smem_layout.outer, 128, a_smem_layout.inner)
    # reduction Y^T[c, (slot,i)] += G^T[c, e] coef^T[e, (slot,i)]:  A = G^T (MN-major), B = coef^T (N = 64)
    sB3 = smem.allocate_tensor(io_dtype, r_smem_layout.outer, 128, r_smem_layout.inner)    # G^T  (A operand)
    sA3 = smem.allocate_tensor(io_dtype, rb_smem_layout.outer, 128, rb_smem_layout.inner)  # coef (B operand)
    if cutlass.const_expr(not K2_ALIAS_A):
        sZ = smem.allocate_tensor(io_dtype, cute.make_layout(NEPI * ZS * 4096), 128)   # zp / g sub-tile ring
    sBias = smem.allocate_tensor(acc_dtype, cute.make_layout(1024), 16)  # b0 [0,640) | c0 [640,1024)
    for i_ in cutlass.range(tidx, 640, NTHREADS):
        sBias[i_] = mB0[i_]
    for i_ in cutlass.range(tidx, 384, NTHREADS):
        sBias[640 + i_] = mC0[i_]  # visible after the TMEM-allocation barrier below

    all_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NTHREADS)
    tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=all_bar)
    tmem.allocate(512)

    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    mc_cons = pipeline.CooperativeGroup(pipeline.Agent.Thread, n_mcast)
    w_bytes = cute.size_in_bytes(io_dtype, cute.select(v_smem_layout, mode=[0, 1, 2]))   # one V stage (16 KB)
    w_prod, w_cons = pipeline.PipelineTmaUmma.create(
        num_stages=VSTAGES, producer_group=one, consumer_group=mc_cons, tx_count=w_bytes,
        barrier_storage=storage.w_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    a0_prod, a0_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES, producer_group=g128, consumer_group=one,
        barrier_storage=storage.a0_mbar.data_ptr()).make_participants()
    a1_prod, a1_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES, producer_group=g128, consumer_group=one,
        barrier_storage=storage.a1_mbar.data_ptr()).make_participants()
    # PipelineTmaAsync.consumer_release arrives only from lane 0 of each consumer warp (is_signaling_thread =
    # lane < cluster size), so the empty-barrier count must be the number of consumer WARPS (4), not 128 threads
    # (round 1's deadlock, exp. 22).
    g4w = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
    z0_prod, z0_cons = pipeline.PipelineTmaAsync.create(
        num_stages=ZS, producer_group=one, consumer_group=g4w, tx_count=8192,
        barrier_storage=storage.z0_mbar.data_ptr()).make_participants()
    z1_prod, z1_cons = pipeline.PipelineTmaAsync.create(
        num_stages=ZS, producer_group=one, consumer_group=g4w, tx_count=8192,
        barrier_storage=storage.z1_mbar.data_ptr()).make_participants()
    gepi = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128 * NEPI)
    ab3_prod, ab3_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=1, producer_group=gepi, consumer_group=one,
        barrier_storage=storage.ab3_mbar.data_ptr()).make_participants()
    y_prod, y_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=gepi,
        barrier_storage=storage.y_mbar.data_ptr()).make_participants()
    q_prod, q_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=QBUF, producer_group=one, consumer_group=gepi,
        barrier_storage=storage.q_mbar.data_ptr()).make_participants()
    zr_prod, zr_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=1, producer_group=gepi, consumer_group=one,
        barrier_storage=storage.zr_mbar.data_ptr()).make_participants()
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=gepi,
        barrier_storage=storage.acc_mbar.data_ptr()).make_participants()

    # ---------------- weight TMA partitions ----------------
    thr = mma.get_slice(0)
    thr2 = mma2.get_slice(0)

    def w_part(tma, mW):
        g = cute.local_tile(mW, (TILE_M, 512, W_KB), (None, None, None), proj=(None, 1, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[1], cute.make_layout(n_mcast),
                                       cute.group_modes(sW, 0, 3), cute.group_modes(thr.partition_B(g), 0, 3))
        return s_, g_, cute.size(g, mode=[3])

    def v_part(tma, mV):
        g = cute.local_tile(mV, (TILE_M, 64, V_KB), (None, None, None), proj=(None, 1, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[1], cute.make_layout(n_mcast),
                                       cute.group_modes(sV, 0, 3), cute.group_modes(thr2.partition_B(g), 0, 3))
        return s_, g_, cute.size(g, mode=[3]), cute.size(g, mode=[2])

    tWG = w_part(tma_wg, mWG)
    tW1 = w_part(tma_w1, mW1)
    tW2 = w_part(tma_w2, mW2)
    tWS = w_part(tma_ws, mWS)
    tV1 = v_part(tma_v1, mV1)
    tV2 = v_part(tma_v2, mV2)
    tV0 = v_part(tma_v0, mV0)

    tCrW = mma.make_fragment_B(sW)       # (1, 2 N-blocks of 256, 1, stages)
    # same SMEM viewed with N=128 MMA atoms (for the third 128-row block of the s0 GEMM)
    sW128 = cute.make_tensor(cute.recast_ptr(cute.recast_ptr(sW.iterator, dtype=io_dtype),
                                             w128_smem_layout.inner), w128_smem_layout.outer)
    tCrW128 = mma128.make_fragment_B(sW128)  # (1, 4 N-blocks of 128, 1, stages)
    tCrV = mma2.make_fragment_B(sV)
    tCrA = mma.make_fragment_A(sA)
    tCrA3 = mma3.make_fragment_A(sB3)  # G^T
    tCrB3 = mma3.make_fragment_B(sA3)  # coefficients

    # ---------------- TMEM ----------------
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    l256 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 256))).layout
    l512 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 512))).layout
    l128 = mma128.make_fragment_C(mma128.partition_shape_C((TILE_M, 128))).layout   # (dead conv1 code only)
    l64q = mma2.make_fragment_C(mma2.partition_shape_C((TILE_M, 64))).layout       # one conv2 half-row
    tAcc512 = cute.make_tensor(tmem_ptr, l512)          # [0, 512)
    tAcc256 = cute.make_tensor(tmem_ptr, l256)          # [0, 256)
    tAccQ = cute.make_tensor(tmem_ptr + Q_COL, l128)    # [256, 384)
    l64 = mma3.make_fragment_C(mma3.partition_shape_C((TILE_M, 64))).layout
    tY = cute.make_tensor(tmem_ptr + Y_COL, l64)        # Y^T [448, 512): lane = channel
    fz = mma2.make_fragment_A(cute.make_tensor(tmem_ptr, z_tmem_layout.outer))[None, None, None, 0]
    tCrZ = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=fz.element_type), fz.layout)

    epi_tiler = ((TILE_M, SUB_COLS),)
    ld_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(SUB_COLS)), acc_dtype),
        cute.zipped_divide(tAcc256, epi_tiler)[None, 0])
    p32 = SUB_COLS // 2
    zf32 = cute.zipped_divide(tAcc256, ((TILE_M, p32),))   # fp32 view of [0,256) in 16-col pieces
    st_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(p32)), acc_dtype), zf32[None, 0])
    lane = tidx % 128
    ld_thr = ld_copy.get_slice(lane)
    st_thr = st_copy.get_slice(lane)
    tD512 = ld_thr.partition_S(cute.zipped_divide(tAcc512, epi_tiler))  # 16 sub-tiles
    tDQ = ld_thr.partition_S(cute.zipped_divide(tAccQ, epi_tiler))      # 4 sub-tiles
    tDY = ld_thr.partition_S(cute.zipped_divide(tY, epi_tiler))         # 4 sub-tiles
    tDZ = st_thr.partition_D(zf32)                                     # 16 packed z pieces
    frag_shape = ld_thr.partition_D(cute.zipped_divide(tAcc256, epi_tiler))[None, None, 0].shape
    rAcc = cute.make_rmem_tensor(frag_shape, acc_dtype)
    r16 = cute.make_rmem_tensor(frag_shape, io_dtype)
    r16_32 = cute.recast_tensor(r16, acc_dtype)
    r16_flat = cute.make_tensor(r16.iterator, cute.make_layout(SUB_COLS))
    r16h = cute.make_rmem_tensor(cute.make_layout(16), io_dtype)
    rS = cute.make_rmem_tensor(cute.make_layout(SUB_COLS), io_dtype)  # staging for saved activations
    rAccf = cute.make_tensor(rAcc.iterator, cute.make_layout(SUB_COLS))
    rQ = cute.make_rmem_tensor(cute.make_layout(4 * SUB_COLS), io_dtype)   # one conv2 row (FP16)

    # tile groups (one tile per CTA of a cluster); real tile count from device memory (capacity buffers)
    num_pairs = cutlass.min(mCnt[0], cute.size(mSlot, mode=[0]) // TILE_M) // CLN
    nctas, _, _ = cute.arch.grid_dim()
    nclusters = nctas // CLN
    cluster_id = bidx // CLN
    # K2_BLOCKED: CTA c processes a contiguous block of tiles (same per-CTA counts as round-robin) instead of c, c+n, ...
    q_ = num_pairs // nclusters
    r_ = num_pairs - q_ * nclusters
    blk0 = cluster_id * q_ + r_
    if cluster_id < r_:
        blk0 = cluster_id * q_ + cluster_id

    # ======================= helpers (trace-time inlined; all staged values passed in) =======================
    def wt(c, slot, t0):
        """probe 128: accumulate wait cycles into mDbg[slot] (one lane of CTA 0 per role)"""
        if cutlass.const_expr(c.probe & 128):
            dbg_t = c.mDbg
            flag = c.wdbg
            dt = cute.arch.clock64() - t0
            if flag:
                dbg_t[slot] = dbg_t[slot] + dt

    def now(c):
        return cute.arch.clock64() if cutlass.const_expr(c.probe & 128) else cutlass.Int64(0)

    def rows_vec(c, dw, node, lr, jrows, cch):
        if cutlass.const_expr(c.probe & 1):      # probe: no gathers / rotation math
            return cute.full((SUB_COLS,), 0.0, acc_dtype) + dw[lr][0]
        acc = None
        for jj, j in enumerate(jrows):
            if cutlass.const_expr(c.probe & 8):   # probe: keep the math, drop the x gathers
                xv = cute.full((SUB_COLS,), 0.5, acc_dtype) + dw[lr][jj]
            else:
                xv = cute.local_tile(c.mX[node, j, None], (SUB_COLS,), (cch,)).load().to(acc_dtype)
            acc = dw[lr][jj] * xv if acc is None else acc + dw[lr][jj] * xv
        return acc

    def rows_vec2(c, dw, node, la, lb, jrows, cch):
        """two M-rows of the same l-block from ONE load of the x rows"""
        acc_a, acc_b = None, None
        for jj, j in enumerate(jrows):
            xv = cute.local_tile(c.mX[node, j, None], (SUB_COLS,), (cch,)).load().to(acc_dtype)
            acc_a = dw[la][jj] * xv if acc_a is None else acc_a + dw[la][jj] * xv
            acc_b = dw[lb][jj] * xv if acc_b is None else acc_b + dw[lb][jj] * xv
        return acc_a, acc_b

    def rad(c, e, col0):
        if cutlass.const_expr(c.probe & 33):     # 1: no producer work, 32: radial loads only
            return cute.full((SUB_COLS,), 1.0, io_dtype)
        # kept in FP16 while prefetched (16 instead of 32 registers per chunk), widened at use
        return cute.local_tile(c.mR[e, None], (SUB_COLS,), (col0 // SUB_COLS,)).load().reshape((SUB_COLS,))

    def push(c, a_prod, grp, va, vb):
        """write 64 K values (two 32-chunks) of this edge into the next ring slot"""
        t0 = c.now(c)
        a_empty = a_prod.acquire_and_advance()
        c.wt(c, 60, t0)
        slot = grp * A_STAGES + a_empty.index
        for h in cutlass.range_constexpr(2):
            c.r16_flat.store((va if h == 0 else vb).to(io_dtype))
            if cutlass.const_expr(c.probe & 16):   # probe 16: stores behind a runtime-false guard (keeps the math)
                if c.lane > 1000:
                    for q16 in cutlass.range_constexpr(2):
                        cute.autovec_copy(cute.local_tile(c.r16_flat, (16,), (q16,)),
                                          c.sA[((c.lane, None), 0, 2 * h + q16, slot)])
            else:
                for q16 in cutlass.range_constexpr(2):
                    cute.autovec_copy(cute.local_tile(c.r16_flat, (16,), (q16,)),
                                      c.sA[((c.lane, None), 0, 2 * h + q16, slot)])
        cute.arch.fence_proxy("async.shared", space="cta")
        a_empty.commit()
        return a_prod

    def produce_m0(c, a_prod, grp, dw, e, n_src, n_tgt):
        # k-tile kt: row = kt // 4 (M0, M1, M2), half = (kt % 4) // 2, 64-ch block kt % 2
        def cols(kt_):
            return (kt_ // 4) * 256 + ((kt_ % 4) // 2) * 128 + (kt_ % 2) * 64
        ra_n = c.rad(c, e, cols(grp))
        rb_n = c.rad(c, e, cols(grp) + SUB_COLS)
        for kt2 in cutlass.range_constexpr(6):
            kt = 2 * kt2 + grp
            row, half, c64 = kt // 4, (kt % 4) // 2, kt % 2
            lr, jrows = M0_ROWS[row][0], ((0,), L1_ROWS, L2_ROWS)[row]
            node = n_src if half == 0 else n_tgt
            ra, rb = ra_n, rb_n
            if cutlass.const_expr(kt2 < 5):
                ra_n = c.rad(c, e, cols(kt + 2))
                rb_n = c.rad(c, e, cols(kt + 2) + SUB_COLS)
            va = c.rows_vec(c, dw, node, lr, jrows, 2 * c64) * ra.to(acc_dtype)
            vb = c.rows_vec(c, dw, node, lr, jrows, 2 * c64 + 1) * rb.to(acc_dtype)
            a_prod = c.push(c, a_prod, grp, va, vb)
        return a_prod

    def block0(c, idx, kk=0):
        b = c.tCrW[(None, None, kk, idx)]
        return cute.make_tensor(b.iterator, cute.make_layout((1, 1), stride=(0, 0)))

    def block1(c, idx, kk=0):
        b = c.tCrW[(None, None, kk, idx)]
        return cute.make_tensor(b[(None, 1)].iterator, cute.make_layout((1, 1), stride=(0, 0)))

    def block128_2(c, idx, kk=0):
        b = c.tCrW128[(None, None, kk, idx)]
        return cute.make_tensor(b[(None, 2)].iterator, cute.make_layout((1, 1), stride=(0, 0)))

    def conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, n_kt, kind):
        t0 = c.now(c)
        acc_empty = acc_prod.acquire_and_advance()
        c.wt(c, 42, t0)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        mma128.set(tcgen05.Field.ACCUMULATE, False)
        for kt in cutlass.range_constexpr(0):
            t0 = c.now(c)
            a_full = a0_cons.wait_and_advance() if kt % 2 == 0 else a1_cons.wait_and_advance()
            c.wt(c, 40, t0)
            slot = (kt % 2) * A_STAGES + a_full.index
            KPS = W_KB // TILE_KB                      # 16-K MMAs per weight slab
            if cutlass.const_expr(kind == "gate" or kind == "m2"):
                # 256-row weights packed two K-slabs per stage (rows 0-255: slab 2i, 256-511: slab 2i+1)
                for sp in cutlass.range_constexpr(TILE_K // (2 * W_KB)):
                    t0 = c.now(c)
                    w_full = w_cons.wait_and_advance()
                    c.wt(c, 41, t0)
                    for kl in cutlass.range_constexpr(2 * KPS):
                        kb = sp * 2 * KPS + kl
                        bw = c.block0(c, w_full.index, kl % KPS) if kl < KPS else c.block1(c, w_full.index, kl % KPS)
                        if cutlass.const_expr((c.probe & 64) == 0):
                            cute.gemm(mma, c.tAcc256, c.tCrA[(None, None, kb, slot)], bw, c.tAcc256)
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    w_full.release()
            for sp in cutlass.range_constexpr(TILE_K // W_KB if (kind != "gate" and kind != "m2") else 0):
                t0 = c.now(c)
                w_full = w_cons.wait_and_advance()
                c.wt(c, 41, t0)
                for kk in cutlass.range_constexpr(KPS):
                    a_op = c.tCrA[(None, None, sp * KPS + kk, slot)]
                    if cutlass.const_expr(kind == "m1"):
                        if cutlass.const_expr((c.probe & 64) == 0):
                            cute.gemm(mma, c.tAcc512, a_op, c.tCrW[(None, None, kk, w_full.index)], c.tAcc512)
                    else:
                        if cutlass.const_expr((c.probe & 64) == 0):
                            cute.gemm(mma, c.tAcc256, a_op, c.block0(c, w_full.index, kk), c.tAcc256)
                        if cutlass.const_expr(kind == "s0"):
                            if cutlass.const_expr((c.probe & 64) == 0):
                                cute.gemm(mma128, c.tAccQ, a_op, c.block128_2(c, w_full.index, kk), c.tAccQ)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                    mma128.set(tcgen05.Field.ACCUMULATE, True)
                w_full.release()
            a_full.release()
        acc_empty.commit()
        return acc_prod, a0_cons, a1_cons, w_cons, mma, mma128

    def conv2_only(c, acc_prod, v_cons, mma2, n_kv):
        t0 = c.now(c)
        acc_empty = acc_prod.acquire_and_advance()
        c.wt(c, 43, t0)
        mma2.set(tcgen05.Field.ACCUMULATE, False)
        for kv in cutlass.range_constexpr(n_kv):
            tv = c.now(c)
            v_full = v_cons.wait_and_advance()
            c.wt(c, 44, tv)
            for kb in cutlass.range_constexpr(V_KB // TILE_KB):
                if cutlass.const_expr((c.probe & 64) == 0):   # probe 64: no MMAs (pipelines intact)
                    cute.gemm(mma2, c.tAccQ, c.tCrZ[(None, None, kv * (V_KB // TILE_KB) + kb)],
                              c.tCrV[(None, None, kb, v_full.index)], c.tAccQ)
                mma2.set(tcgen05.Field.ACCUMULATE, True)
            v_full.release()
        acc_empty.commit()
        return acc_prod, v_cons, mma2

    def red_only(c, ab3_cons, mma3, first_red):
        t0 = c.now(c)
        ab3_full = ab3_cons.wait_and_advance()
        c.wt(c, 45, t0)
        mma3.set(tcgen05.Field.ACCUMULATE, not first_red)
        for kb in cutlass.range_constexpr(cute.size(c.tCrA3, mode=[2])):
            if cutlass.const_expr((c.probe & 64) == 0):   # probe 64: no MMAs (pipelines intact)
                cute.gemm(mma3, c.tY, c.tCrA3[(None, None, kb, 0)], c.tCrB3[(None, None, kb, 0)], c.tY)
            mma3.set(tcgen05.Field.ACCUMULATE, True)
        ab3_full.release()
        return ab3_cons, mma3

    def conv2_half(c, q_prod, v_cons, mma2, n_kv):
        qe = q_prod.acquire_and_advance()
        tq = cute.make_tensor(c.tmem_ptr + Q_COL + qe.index * 64, c.l64q)
        mma2.set(tcgen05.Field.ACCUMULATE, False)
        for kv in cutlass.range_constexpr(n_kv):
            v_full = v_cons.wait_and_advance()
            for kb in cutlass.range_constexpr(V_KB // TILE_KB):
                if cutlass.const_expr((c.probe & 64) == 0):
                    cute.gemm(mma2, tq, c.tCrZ[(None, None, kv * (V_KB // TILE_KB) + kb)],
                              c.tCrV[(None, None, kb, v_full.index)], tq)
                mma2.set(tcgen05.Field.ACCUMULATE, True)
            v_full.release()
        qe.commit()
        return q_prod, v_cons, mma2

    def conv2_rows_h(c, q_prod, zr_cons, v_cons, ab3_cons, mma2, mma3, n_kv, n_rows, first_chain, defer_last=False):
        zr_full = zr_cons.wait_and_advance()   # this phase's z is in TMEM
        for h in cutlass.range_constexpr(2):
            q_prod, v_cons, mma2 = conv2_half(c, q_prod, v_cons, mma2, n_kv)
        for r in cutlass.range_constexpr(n_rows):
            if cutlass.const_expr(r + 1 < n_rows):
                for h in cutlass.range_constexpr(2):
                    q_prod, v_cons, mma2 = conv2_half(c, q_prod, v_cons, mma2, n_kv)
            if cutlass.const_expr(not (defer_last and r == n_rows - 1)):
                ab3_cons, mma3 = c.red_only(c, ab3_cons, mma3, first_chain and r == 0)
        zr_full.release()
        return q_prod, zr_cons, v_cons, ab3_cons, mma2, mma3

    def conv2_rows(c, acc_prod, v_cons, ab3_cons, mma2, mma3, n_kv, n_rows, first_chain, defer_last=False):
        """conv2(R+1) is issued before reduction(R) so its weight stream and MMAs
        overlap the epilogue's coefficient writes for row R"""
        acc_prod, v_cons, mma2 = c.conv2_only(c, acc_prod, v_cons, mma2, n_kv)
        for r in cutlass.range_constexpr(n_rows):
            if cutlass.const_expr(r + 1 < n_rows):
                acc_prod, v_cons, mma2 = c.conv2_only(c, acc_prod, v_cons, mma2, n_kv)
            if cutlass.const_expr(not (defer_last and r == n_rows - 1)):
                ab3_cons, mma3 = c.red_only(c, ab3_cons, mma3, first_chain and r == 0)
        return acc_prod, v_cons, ab3_cons, mma2, mma3

    kk = lane % 16
    kb_ = lane // 16
    r16c = cute.make_rmem_tensor(cute.make_layout(16), io_dtype)
    rGate = cute.make_rmem_tensor(cute.make_layout(256 // NEPI), io_dtype)
    zero16 = cutlass.Float16(0.0)

    def zread(c, z0c, z1c, item, dst):
        """epilogue: take K2 item `item` (32 FP16 of this edge) from the SMEM ring into dst (32 regs)"""
        full = z0c.wait_and_advance()
        sv = cute.make_tensor(c.sZ.iterator + full.index * 4096 + c.lane * 8,
                              cute.make_layout((8, 4), stride=(1, 1024)))
        cute.autovec_copy(sv, cute.make_tensor(dst.iterator, cute.make_layout((8, 4))))
        full.release()
        return z0c, z1c

    def bias_vec(c, mb, col0):
        """mb: 0 -> b0, 1 -> c0 (both staged in SMEM)"""
        return cute.local_tile(c.sBias, (SUB_COLS,), ((col0 + 640 * mb) // SUB_COLS,)).load()

    def gate_z(c, acc_cons, z0c, z1c, n_sub, mode, e):
        """z = act(acc [+ bias]) (FP16) written in place to TMEM cols [0, n_sub*16).
        mode: 'm1' gate idx (0,1,0,1) per 128 cols; 'm2' gate idx 1; 's0' SiLU|gate0|gate1 + b0[256:]"""
        def zp_load(sb_, buf):
            mrow_ = (3 if mode == "m1" else (7 if mode == "m2" else 0)) + sb_ // 4
            cute.autovec_copy(cute.local_tile(c.mSaveZ[e, None], (SUB_COLS,), ((mrow_ * 128 + (sb_ % 4) * SUB_COLS) // SUB_COLS,)),
                              cute.make_tensor(buf.iterator, cute.make_layout((8, SUB_COLS // 8))))
        t0 = c.now(c)
        acc_full = acc_cons.wait_and_advance()
        c.wt(c, 50, t0)
        for sb in cutlass.range_constexpr(n_sub if (c.probe & 2) == 0 else 0):   # probe 2: no transform
            item0 = 8 if mode == "m1" else (24 if mode == "m2" else 32)
            z0c, z1c = c.zread(c, z0c, z1c, item0 + sb, c.rS)
            c.rAccf.store(c.rS.load().to(acc_dtype))   # zp includes the conv1 bias
            if cutlass.const_expr(c.save_act and SAVE_LATE):
                c.rS.store(c.rAccf.load().to(io_dtype))   # stored to global after the z TMEM store
            if cutlass.const_expr(c.save_act and (SAVE_PROBE & 2) == 0 and not SAVE_LATE):
                mrow = (3 if mode == "m1" else (7 if mode == "m2" else 0)) + sb // 4
                c.r16_flat.store(c.rAccf.load().to(io_dtype))  # pre-activation (incl. bias); r16 reused (no extra regs)
                cute.autovec_copy(cute.make_tensor(c.r16_flat.iterator, cute.make_layout((8, SUB_COLS // 8))), cute.local_tile(c.mSaveZ[e if cutlass.const_expr((SAVE_PROBE & 1) == 0) else c.lane, None], (SUB_COLS,), ((mrow * 128 + (sb % 4) * SUB_COLS) // SUB_COLS,)))
            if cutlass.const_expr(mode == "s0" and sb < 4):
                vf = c.rAccf.load()
                c.r16_flat.store((vf * (0.5 + 0.5 * cute.math.tanh(0.5 * vf, fastmath=True))).to(io_dtype))  # SiLU
            else:
                if cutlass.const_expr(mode == "m1"):
                    go = ((sb // 4) % 2) * 128 + (sb % 4) * SUB_COLS
                elif cutlass.const_expr(mode == "m2"):
                    go = 128 + (sb % 4) * SUB_COLS
                else:
                    go = ((sb // 4) - 1) * 128 + (sb % 4) * SUB_COLS
                gv = cute.local_tile(c.rGate, (SUB_COLS,), (go // SUB_COLS,)).load().to(acc_dtype)
                c.r16_flat.store((c.rAccf.load() * gv).to(io_dtype))
            cute.copy(c.st_copy, c.r16_32, c.tDZ[None, None, sb])
            if cutlass.const_expr(c.save_act and SAVE_LATE):
                mrow = (3 if mode == "m1" else (7 if mode == "m2" else 0)) + sb // 4
                cute.autovec_copy(cute.make_tensor(c.rS.iterator, cute.make_layout((8, SUB_COLS // 8))), cute.local_tile(c.mSaveZ[e, None], (SUB_COLS,), ((mrow * 128 + (sb % 4) * SUB_COLS) // SUB_COLS,)))
        cute.arch.fence_view_async_tmem_store()
        acc_full.release()
        return acc_cons, z0c, z1c

    def reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, lr, rows, bias_col0, zero_first, mrow, e):
        coef = {i_: c.mDinv[dinv, i_ * 9 + lr].to(io_dtype) for i_ in rows}
        t0 = c.now(c)
        acc_full = acc_cons.wait_and_advance()
        c.wt(c, 51, t0)
        # read the whole conv2 row out of TMEM first and give the accumulator back to the MMA
        # warp right away (conv2(R+1) overlaps the G^T / coefficient SMEM writes of row R).
        # The reduction buffers (ab3) are only needed for the SMEM writes below, so the Q read
        # does not wait for reduction(R-1) to finish.
        for sb in cutlass.range_constexpr(4 if (c.probe & 4) == 0 else 0):
            cute.copy(c.ld_copy, c.tDQ[None, None, sb], c.rAcc)
            if cutlass.const_expr(bias_col0 >= 0):
                c.rAccf.store(c.rAccf.load() + c.bias_vec(c, 1, bias_col0 + sb * SUB_COLS))
            cute.local_tile(c.rQ, (SUB_COLS,), (sb,)).store(c.rAcc.load().to(io_dtype))
        acc_full.release()
        t0 = c.now(c)
        ab3_empty = ab3_prod.acquire_and_advance()
        c.wt(c, 52, t0)
        if cutlass.const_expr(zero_first):
            for j in cutlass.range_constexpr(16):
                c.r16c[j] = c.zero16
            for h in cutlass.range_constexpr(4):
                cute.autovec_copy(c.r16c, cute.local_tile(c.sA3[((None, c.kk), 0, c.kb_, 0)], (16,), (h,)))
        for sb in cutlass.range_constexpr(4 if (c.probe & 4) == 0 else 0):
            qv = cute.local_tile(c.rQ, (SUB_COLS,), (sb,))
            if cutlass.const_expr(c.save_act and SAVE_V):  # conv2 output (contract v2: not saved)
                cute.autovec_copy(qv, cute.local_tile(c.mSaveV[e, None], (SUB_COLS,), (mrow * 4 + sb,)))
            for h in cutlass.range_constexpr(2):
                c0 = sb * SUB_COLS + h * 16
                cute.autovec_copy(cute.local_tile(qv, (16,), (h,)),
                                  cute.local_tile(c.sB3[(((None, c0 // 64), c.kk), 0, c.kb_, 0)], (16,), ((c0 % 64) // 16,)))
        for hh in cutlass.range_constexpr(2 if (c.probe & 4) == 0 else 0):
            h = slot_base // 16 + hh * ((slot_base + 8) // 16 - slot_base // 16)
            for j in cutlass.range_constexpr(16):
                v16 = c.zero16
                for i_ in rows:
                    v16 = cutlass.select_(slot_base + i_ == h * 16 + j, coef[i_], v16)
                c.r16c[j] = v16
            cute.autovec_copy(c.r16c, cute.local_tile(c.sA3[((None, c.kk), 0, c.kb_, 0)], (16,), (h,)))
        if cutlass.const_expr((SAVE_PROBE & 8) == 0):   # probe 8: no proxy fence (timing only, may be wrong)
            cute.arch.fence_proxy("async.shared", space="cta")
        ab3_empty.commit()
        return acc_cons, ab3_prod

    def load_w(c, w_prod, tw, tma):
        sW_, gW_, n = tw
        for kw in cutlass.range(n):
            w_empty = w_prod.acquire_and_advance()
            cute.copy(tma, gW_[(None, 0, kw if cutlass.const_expr((c.probe & 256) == 0) else 0)], sW_[(None, w_empty.index)],
                      tma_bar_ptr=w_empty.barrier, mcast_mask=c.mcast_mask)
        return w_prod

    def load_v(c, v_prod, tv, tma):
        sV_, gV_, n, nrow = tv
        for q in cutlass.range_constexpr(nrow):
            for kv in cutlass.range(n):
                v_empty = v_prod.acquire_and_advance()
                if cutlass.const_expr(K2T_CP in (2, 3)):
                    cute.copy(tma, gV_[(None, q if cutlass.const_expr((c.probe & 256) == 0) else 0, kv if cutlass.const_expr((c.probe & 256) == 0) else 0)], sV_[(None, v_empty.index)],
                              tma_bar_ptr=v_empty.barrier, mcast_mask=c.mcast_mask, cache_policy=cutlass.Int64(CP_EVICT_LAST))
                else:
                    cute.copy(tma, gV_[(None, q if cutlass.const_expr((c.probe & 256) == 0) else 0, kv if cutlass.const_expr((c.probe & 256) == 0) else 0)], sV_[(None, v_empty.index)],
                              tma_bar_ptr=v_empty.barrier, mcast_mask=c.mcast_mask)
        return v_prod

    import types as _types
    c = _types.SimpleNamespace()
    c.save_act = save_act
    c.mSaveZ = mSaveZ
    c.mSaveV = mSaveV
    c.rS = rS
    c.rQ = rQ
    c.ld_thr = ld_thr
    c.epi_tiler = epi_tiler
    c.rQ4 = [cute.make_rmem_tensor(frag_shape, acc_dtype) for _ in range(4)]
    c.sZ = sZ
    c.zread = zread
    c.rZ = [cute.make_rmem_tensor(cute.make_layout(SUB_COLS), io_dtype) for _ in range(K2_PF)]
    c.probe = probe
    c.mDbg = mDbg
    # one timing lane per role in CTA 0: epilogue tidx 0, producer group 0 tidx 128, MMA warp tidx 384
    c.wdbg = bidx == 0 and (tidx == 0 or tidx == 128 or tidx == MMA_WARP * 32)
    c.wt = wt
    c.now = now
    c.mX = mX
    c.sBias = sBias
    c.r16h = r16h
    c.mD = mD
    c.mDinv = mDinv
    c.mR = mR
    c.r16_flat = r16_flat
    c.sA = sA
    c.lane = lane
    c.tCrW128 = tCrW128
    c.tCrW = tCrW
    acc_prod = acc_prod
    acc_cons = acc_cons
    mma128 = mma128
    mma3 = mma3
    mma2 = mma2
    mma = mma
    a0_cons = a0_cons
    a1_cons = a1_cons
    w_cons = w_cons
    c.tCrA3 = tCrA3
    c.tCrB3 = tCrB3
    c.tCrA = tCrA
    c.tAcc512 = tAcc512
    c.tAcc256 = tAcc256
    c.tAccQ = tAccQ
    c.tmem_ptr = tmem_ptr
    c.l64q = l64q
    c.tCrZ = tCrZ
    c.tCrV = tCrV
    ab3_cons = ab3_cons
    ab3_prod = ab3_prod
    c.tY = tY
    c.ld_copy = ld_copy
    c.tDQ = tDQ
    c.tD512 = tD512
    c.rAcc = rAcc
    c.rAccf = rAccf
    c.mB0 = mB0
    c.mC0 = mC0
    c.rGate = rGate
    c.st_copy = st_copy
    c.r16_32 = r16_32
    c.tDZ = tDZ
    c.r16c = r16c
    c.zero16 = zero16
    c.sA3 = sA3
    c.sB3 = sB3
    c.kk = kk
    c.kb_ = kb_
    w_prod = w_prod
    c.mcast_mask = mcast_mask
    c.produce_m0 = produce_m0
    c.rows_vec = rows_vec
    c.rad = rad
    c.push = push
    c.block0 = block0
    c.block128_2 = block128_2
    c.block1 = block1
    c.conv1 = conv1
    c.conv2_only = conv2_only
    c.red_only = red_only
    c.conv2_rows = conv2_rows
    c.bias_vec = bias_vec
    c.gate_z = gate_z
    c.reduce_row = reduce_row
    c.load_w = load_w
    c.load_v = load_v

    # ======================= warps 4-11: 2nd epilogue WG (4-7) + idle (8-11), or idle =======================
    if cutlass.const_expr(NEPI == 2):
        if warp_idx >= 8 and warp_idx < 12:
            set_regs(REGS_IDLE)
    else:
        if warp_idx >= 4 and warp_idx < 12:
            set_regs(REGS_PROD)

    # ======================= TMA (warp 13) =======================
    if warp_idx >= 12:
        set_regs(REGS_CTRL)
    if warp_idx == TMA_WARP:
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            w_prod = load_v(c, w_prod, tV1, tma_v1)
            w_prod = load_v(c, w_prod, tV2, tma_v2)
            w_prod = load_v(c, w_prod, tV0, tma_v0)
        w_prod.tail()
    if warp_idx == TMA_WARP + 1:   # whole warp 14 (acquire elects one lane via elect.sync: a single active thread would hang); zp / g sub-tiles by TMA, in the epilogue's consumption order
        zl = cute.make_layout((16, 256, ZS), stride=(256, 1, 4096))
        gZv = cute.group_modes(cute.local_tile(mZt, (16, 256), (None, 0)), 0, 2)
        gGv = cute.group_modes(cute.local_tile(mGt, (16, 256), (None, 0)), 0, 2)
        sZ0_, gZ_ = cpasync.tma_partition(tma_zt, 0, cute.make_layout(1), cute.group_modes(cute.make_tensor(sZ.iterator, zl), 0, 2), gZv)
        sG0_, gG_ = cpasync.tma_partition(tma_gt, 0, cute.make_layout(1), cute.group_modes(cute.make_tensor(sZ.iterator, zl), 0, 2), gGv)
        sZ1_, _ = cpasync.tma_partition(tma_zt, 0, cute.make_layout(1), cute.group_modes(cute.make_tensor(sZ.iterator + ZS * 4096, zl), 0, 2), gZv)
        sG1_, _ = cpasync.tma_partition(tma_gt, 0, cute.make_layout(1), cute.group_modes(cute.make_tensor(sZ.iterator + ZS * 4096, zl), 0, 2), gGv)
        cpol = cutlass.Int64(CP_EVICT_FIRST)
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            tile = (blk0 + (it - cluster_id) // nclusters) if K2_BLOCKED else CLN * it + cta_rank
            for kind, cb in K2_ITEMS:
                ring = 0 if cutlass.const_expr(NEPI == 1) else (cb % 4) // 2   # channel half -> epilogue WG
                if cutlass.const_expr(ring == 0):
                    empty = z0_prod.acquire_and_advance()
                    if cutlass.const_expr(kind == 1):
                        cute.copy(tma_gt, gG_[(None, tile * 8 + cb)], sG0_[(None, empty.index)], tma_bar_ptr=empty.barrier, cache_policy=cpol)
                    else:
                        cute.copy(tma_zt, gZ_[(None, tile * 36 + cb)], sZ0_[(None, empty.index)], tma_bar_ptr=empty.barrier, cache_policy=cpol)
                else:
                    empty = z1_prod.acquire_and_advance()
                    if cutlass.const_expr(kind == 1):
                        cute.copy(tma_gt, gG_[(None, tile * 8 + cb)], sG1_[(None, empty.index)], tma_bar_ptr=empty.barrier, cache_policy=cpol)
                    else:
                        cute.copy(tma_zt, gZ_[(None, tile * 36 + cb)], sZ1_[(None, empty.index)], tma_bar_ptr=empty.barrier, cache_policy=cpol)
        if cutlass.const_expr(NEPI == 2):
            z1_prod.tail()
        z0_prod.tail()

    # ======================= MMA (warp 12) =======================
    if warp_idx == MMA_WARP:
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            ti = (it - cluster_id) // nclusters
            dbg = bidx == 0 and (ti == 2 or ti == 3) and tidx % 32 == 0
            dbase = (ti - 2) * 64 + 32
            if dbg:
                mDbg[dbase + 0] = cute.arch.clock64()
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 12, "gate")                      # 1. gate GEMM -> [0,256)

            if dbg:

                mDbg[dbase + 1] = cute.arch.clock64()
            y_empty = y_prod.acquire_and_advance()  # m=1 conv1 needs all 512 cols
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 16, "m1")                        # 2. m=1

            if dbg:

                mDbg[dbase + 2] = cute.arch.clock64()
            q_prod, zr_cons, w_cons, ab3_cons, mma2, mma3 = conv2_rows_h(c, q_prod, zr_cons, w_cons, ab3_cons, mma2, mma3, tV1[2], 4, True, True)
            if dbg:
                mDbg[dbase + 5] = cute.arch.clock64()
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 8, "m2")                         # 3. m=2
            ab3_cons, mma3 = red_only(c, ab3_cons, mma3, False)   # deferred last m1 reduction (overlaps m2 conv1)

            if dbg:

                mDbg[dbase + 3] = cute.arch.clock64()
            q_prod, zr_cons, w_cons, ab3_cons, mma2, mma3 = conv2_rows_h(c, q_prod, zr_cons, w_cons, ab3_cons, mma2, mma3, tV2[2], 2, False, True)
            if dbg:
                mDbg[dbase + 6] = cute.arch.clock64()
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 12, "s0")                        # 4. m=0 s0 -> [0,384)
            ab3_cons, mma3 = red_only(c, ab3_cons, mma3, False)   # deferred last m2 reduction (overlaps s0 conv1)

            if dbg:

                mDbg[dbase + 4] = cute.arch.clock64()
            q_prod, zr_cons, w_cons, ab3_cons, mma2, mma3 = conv2_rows_h(c, q_prod, zr_cons, w_cons, ab3_cons, mma2, mma3, tV0[2], 3, False)
            if dbg:
                mDbg[dbase + 7] = cute.arch.clock64()
            y_empty.commit()

    # ======================= transform / epilogue (WG w = warps 4w..4w+3, channels [64w, 64w+64) if NEPI == 2) =======================
    def mine(w, q):
        """channel quarter q (32 cols) belongs to WG w"""
        return NEPI == 1 or q // 2 == w

    def gidx(gs):
        """compact register index of gate sub-tile gs (0..7) inside this WG's rGate"""
        return gs if NEPI == 1 else (gs // 4) * 2 + (gs % 4) % 2

    def zread2(c, zc, zbase, dst):
        full = zc.wait_and_advance()
        sv = cute.make_tensor(c.sZ.iterator + (full.index + zbase) * 4096 + c.lane * 8,
                              cute.make_layout((8, 4), stride=(1, 1024)))
        cute.autovec_copy(sv, cute.make_tensor(dst.iterator, cute.make_layout((8, 4))))
        if cutlass.const_expr(K2W_DBG & 1):
            cute.arch.sync_warp()
        full.release()
        return zc

    def gate_zw(c, w, acc_cons, zr_prod, zc, n_sub, mode):
        acc_full = acc_cons.wait_and_advance()
        for sb in cutlass.range_constexpr(n_sub):
            if cutlass.const_expr(mine(w, sb % 4)):
                zc = zread2(c, zc, w * ZS, c.rS)
                c.rAccf.store(c.rS.load().to(acc_dtype))   # zp includes the conv1 bias
                if cutlass.const_expr(mode == "s0" and sb < 4):
                    vf = c.rAccf.load()
                    c.r16_flat.store((vf * (0.5 + 0.5 * cute.math.tanh(0.5 * vf, fastmath=True))).to(io_dtype))  # SiLU
                else:
                    if cutlass.const_expr(mode == "m1"):
                        go = ((sb // 4) % 2) * 128 + (sb % 4) * SUB_COLS
                    elif cutlass.const_expr(mode == "m2"):
                        go = 128 + (sb % 4) * SUB_COLS
                    else:
                        go = ((sb // 4) - 1) * 128 + (sb % 4) * SUB_COLS
                    gv = cute.local_tile(c.rGate, (SUB_COLS,), (gidx(go // SUB_COLS),)).load().to(acc_dtype)
                    c.r16_flat.store((c.rAccf.load() * gv).to(io_dtype))
                cute.copy(c.st_copy, c.r16_32, c.tDZ[None, None, sb])
        cute.arch.fence_view_async_tmem_store()
        acc_full.release()
        zr_e = zr_prod.acquire_and_advance()
        zr_e.commit()
        return acc_cons, zr_prod, zc

    def reduce_roww(c, w, q_cons, ab3_prod, slot_base, dinv, lr, rows, bias_col0, zero_first):
        do_coef = w == 0 if (NEPI == 1 or K2W_RED != 1) else w == 1
        if cutlass.const_expr(do_coef):
            coef = {i_: c.mDinv[dinv, i_ * 9 + lr].to(io_dtype) for i_ in rows}
        for h in cutlass.range_constexpr(2):
            q_full = q_cons.wait_and_advance()
            tq = cute.make_tensor(c.tmem_ptr + Q_COL + q_full.index * 64, c.l64q)
            tdq = c.ld_thr.partition_S(cute.zipped_divide(tq, c.epi_tiler))
            for j in cutlass.range_constexpr(2):
                sb = 2 * h + j
                if cutlass.const_expr(mine(w, sb) if (NEPI == 1 or K2W_RED == 0) else w == 0):
                    cute.copy(c.ld_copy, tdq[None, None, j], c.rQ4[sb])
            cute.arch.fence_view_async_tmem_load()
            q_full.release()
        for sb in cutlass.range_constexpr(4):
            if cutlass.const_expr(mine(w, sb) if (NEPI == 1 or K2W_RED == 0) else w == 0):
                qf = cute.make_tensor(c.rQ4[sb].iterator, cute.make_layout(SUB_COLS))
                if cutlass.const_expr(bias_col0 >= 0):
                    qf.store(qf.load() + c.bias_vec(c, 1, bias_col0 + sb * SUB_COLS))
                cute.local_tile(c.rQ, (SUB_COLS,), (sb,)).store(qf.load().to(io_dtype))
        ab3_empty = ab3_prod.acquire_and_advance()
        if cutlass.const_expr(do_coef and zero_first):
            for j in cutlass.range_constexpr(16):
                c.r16c[j] = c.zero16
            for h in cutlass.range_constexpr(4):
                cute.autovec_copy(c.r16c, cute.local_tile(c.sA3[((None, c.kk), 0, c.kb_, 0)], (16,), (h,)))
        for sb in cutlass.range_constexpr(4):
            if cutlass.const_expr(mine(w, sb) if (NEPI == 1 or K2W_RED == 0) else w == 0):
                qv = cute.local_tile(c.rQ, (SUB_COLS,), (sb,))
                for h in cutlass.range_constexpr(2):
                    c0 = sb * SUB_COLS + h * 16
                    cute.autovec_copy(cute.local_tile(qv, (16,), (h,)),
                                      cute.local_tile(c.sB3[(((None, c0 // 64), c.kk), 0, c.kb_, 0)], (16,), ((c0 % 64) // 16,)))
        if cutlass.const_expr(do_coef):
            for hh in cutlass.range_constexpr(2):
                h = slot_base // 16 + hh * ((slot_base + 8) // 16 - slot_base // 16)
                for j in cutlass.range_constexpr(16):
                    v16 = c.zero16
                    for i_ in rows:
                        v16 = cutlass.select_(slot_base + i_ == h * 16 + j, coef[i_], v16)
                    c.r16c[j] = v16
                cute.autovec_copy(c.r16c, cute.local_tile(c.sA3[((None, c.kk), 0, c.kb_, 0)], (16,), (h,)))
        cute.arch.fence_proxy("async.shared", space="cta")
        if cutlass.const_expr(K2W_DBG & 32):
            c.epi_bar.arrive_and_wait()
        ab3_empty.commit()
        return q_cons, ab3_prod

    def epi_role(c, w, acc_cons, zc, ab3_prod, y_cons, q_cons, zr_prod):
        cluster_id = c.cluster_id
        num_pairs = c.num_pairs
        nclusters = c.nclusters
        blk0 = c.blk0
        cta_rank = c.cta_rank
        mSlot = c.mSlot
        bidx = c.bidx
        tidx = c.tidx
        mDbg = c.mDbg
        rGate = c.rGate
        lane = c.lane
        ld_copy = c.ld_copy
        tDY = c.tDY
        rAcc = c.rAcc
        mTileNodes = c.mTileNodes
        mNodeOut = c.mNodeOut
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            tile = (blk0 + (it - cluster_id) // nclusters) if K2_BLOCKED else CLN * it + cta_rank
            e = tile * TILE_M + lane
            slot_base = mSlot[e] * 9
            ti = (it - cluster_id) // nclusters
            dbg = bidx == 0 and (ti == 2 or ti == 3) and tidx == 0
            dbase = (ti - 2) * 64
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 0] = cute.arch.clock64()
            dinv = e
            # 1. gate (staged sigmoid) -> registers (FP16), this WG's channel half only
            acc_full = acc_cons.wait_and_advance()
            for sb in cutlass.range_constexpr(8):
                if cutlass.const_expr(mine(w, sb % 4)):
                    zc = zread2(c, zc, w * ZS, cute.local_tile(rGate, (SUB_COLS,), (gidx(sb),)))
            acc_full.release()
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 20] = cute.arch.clock64()
            # 2. m=1 (rows M3..M6)
            acc_cons, zr_prod, zc = gate_zw(c, w, acc_cons, zr_prod, zc, 16, "m1")
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 1] = cute.arch.clock64()
            for q in cutlass.range_constexpr(4):
                q_cons, ab3_prod = reduce_roww(c, w, q_cons, ab3_prod, slot_base, dinv, M1_ROWS[q][0], M1_ROWS[q][1], -1, q == 0)
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 4] = cute.arch.clock64()
            # 3. m=2 (rows M7, M8)
            acc_cons, zr_prod, zc = gate_zw(c, w, acc_cons, zr_prod, zc, 8, "m2")
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 2] = cute.arch.clock64()
            for q in cutlass.range_constexpr(2):
                q_cons, ab3_prod = reduce_roww(c, w, q_cons, ab3_prod, slot_base, dinv, M2_ROWS[q][0], M2_ROWS[q][1], -1, False)
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 5] = cute.arch.clock64()
            # 4. m=0 (rows M0..M2), conv2 bias c0
            acc_cons, zr_prod, zc = gate_zw(c, w, acc_cons, zr_prod, zc, 12, "s0")
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 3] = cute.arch.clock64()
            for q in cutlass.range_constexpr(3):
                q_cons, ab3_prod = reduce_roww(c, w, q_cons, ab3_prod, slot_base, dinv, M0_ROWS[q][0], M0_ROWS[q][1], q * 128, False)
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 6] = cute.arch.clock64()
            # 5. node messages (Y^T sub-tile sb = rows 32 sb .. 32 sb + 31)
            y_full = y_cons.wait_and_advance()
            for sb in cutlass.range_constexpr(2):
                if cutlass.const_expr(NEPI == 1 or (sb == w if K2W_Y == 0 else w == 1)):
                    cute.copy(ld_copy, tDY[None, None, sb], rAcc)
                    for k in cutlass.range_constexpr(SUB_COLS):
                        n = sb * SUB_COLS + k
                        if cutlass.const_expr(n < 9 * MAX_SLOTS):
                            node = mTileNodes[tile, n // 9]
                            if node >= 0:
                                mNodeOut[node, n % 9, lane] = rAcc[k]
            y_full.release()
            if cutlass.const_expr(w == 0):
                if dbg:
                    mDbg[dbase + 21] = cute.arch.clock64()

    c.cluster_id = cluster_id
    c.epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128 * NEPI)
    c.num_pairs = num_pairs
    c.nclusters = nclusters
    c.blk0 = blk0
    c.cta_rank = cta_rank
    c.mSlot = mSlot
    c.bidx = bidx
    c.tidx = tidx
    c.mDbg = mDbg
    c.rGate = rGate
    c.lane = lane
    c.ld_copy = ld_copy
    c.tDY = tDY
    c.rAcc = rAcc
    c.mTileNodes = mTileNodes
    c.mNodeOut = mNodeOut
    if warp_idx < 4:
        set_regs(REGS_EPI)
        epi_role(c, 0, acc_cons, z0_cons, ab3_prod, y_cons, q_cons, zr_prod)
    if cutlass.const_expr(NEPI == 2):
        if warp_idx >= 4 and warp_idx < 8:
            set_regs(REGS_EPI)
            epi_role(c, 1, acc_cons, z1_cons, ab3_prod, y_cons, q_cons, zr_prod)

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr)


def ilv(t: cute.Tensor):
    """tile-blocked edge interleave: (E/128, ncols/v, 128, v) contiguous -> logical (E, ncols)
    view; edge e = 128 * tile + el, column c at tile*128*ncols + (c // v)*128*v + el*v + c % v.
    A warp's 16-byte accesses to one column group are contiguous across edges (coalesced),
    each thread still sees 16-byte vectors, and one tile's data is one contiguous block
    (a plain (ncols/v, E, v) interleave spreads a tile over ncols/v regions E*16 B apart and
    thrashes the TLB: dh stores were 2.5x slower)."""
    return cute.make_tensor(t.iterator, cute.make_layout(
        ((t.shape[2], t.shape[0]), (t.shape[3], t.shape[1])),
        stride=((t.stride[2], t.stride[0]), (t.stride[3], t.stride[1]))))


@cute.jit
def block_fwd_host(wg: cute.Tensor, w1: cute.Tensor, w2: cute.Tensor, ws: cute.Tensor,
                   v1: cute.Tensor, v2: cute.Tensor, v0: cute.Tensor, b0: cute.Tensor, c0: cute.Tensor,
                   x: cute.Tensor, src: cute.Tensor, tgt: cute.Tensor, d: cute.Tensor, r: cute.Tensor,
                   dinv: cute.Tensor, slot: cute.Tensor, tile_nodes: cute.Tensor, node_out: cute.Tensor, dbg: cute.Tensor,
                   cnt: cute.Tensor,
                   save_z: cute.Tensor, save_g: cute.Tensor, save_v: cute.Tensor,
                   num_ctas: cutlass.Int32, stream: cuda.CUstream, probe: cutlass.Constexpr = 0,
                   save_act: cutlass.Constexpr = False):
    K, MN = tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN

    def make(a_src, n, am=K, bm=K):
        return cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            io_dtype, acc_dtype, (128, n, 16), tcgen05.CtaGroup.ONE, a_src, am, bm))

    mma = make(tcgen05.OperandSource.SMEM, 256)
    mma128 = make(tcgen05.OperandSource.SMEM, 128)
    mma2 = make(tcgen05.OperandSource.TMEM, 64)   # conv2 half-rows
    mma3 = make(tcgen05.OperandSource.SMEM, 64, MN, MN)
    w_l = sm100_utils.make_smem_layout_b(mma, (TILE_M, 512, W_KB), io_dtype, W_STAGES)
    w128_l = sm100_utils.make_smem_layout_b(mma128, (TILE_M, 512, W_KB), io_dtype, W_STAGES)
    a_l = sm100_utils.make_smem_layout_a(mma, (TILE_M, 512, TILE_K), io_dtype, 2 * A_STAGES)
    v_l = sm100_utils.make_smem_layout_b(mma2, (TILE_M, 64, V_KB), io_dtype, VSTAGES)
    z_l = sm100_utils.make_smem_layout_a(mma2, (TILE_M, 64, 512), io_dtype, 1)
    r_l = sm100_utils.make_smem_layout_a(mma3, (TILE_M, 64, 128), io_dtype, 1)
    rb_l = sm100_utils.make_smem_layout_b(mma3, (TILE_M, 64, 128), io_dtype, 1)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER), (mma.thr_id,))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)

    def tma_w(t):
        return cute.nvgpu.make_tiled_tma_atom_B(op, t, cute.select(w_l, mode=[0, 1, 2]),
                                                (TILE_M, 512, W_KB), mma, cta_layout_vmnk.shape)

    def tma_v(t):
        return cute.nvgpu.make_tiled_tma_atom_B(op, t, cute.select(v_l, mode=[0, 1, 2]),
                                                (TILE_M, 64, V_KB), mma2, cta_layout_vmnk.shape)

    a_wg, t_wg = tma_w(wg)
    a_w1, t_w1 = tma_w(w1)
    a_w2, t_w2 = tma_w(w2)
    a_ws, t_ws = tma_w(ws)
    a_v1, t_v1 = tma_v(v1)
    a_v2, t_v2 = tma_v(v2)
    a_v0, t_v0 = tma_v(v0)
    def flat2d(t):
        n = cute.size(t)
        return cute.make_tensor(t.iterator, cute.make_layout((n // 256, 256), stride=(256, 1)))
    st_l = cute.make_layout((16, 256), stride=(256, 1))
    a_zt, t_zt = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), flat2d(save_z), st_l, (16, 256))
    a_gt, t_gt = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), flat2d(save_g), st_l, (16, 256))
    block_fwd_kernel(mma, mma128, mma2, mma3,
                     a_wg, t_wg, a_w1, t_w1, a_w2, t_w2, a_ws, t_ws,
                     a_v1, t_v1, a_v2, t_v2, a_v0, t_v0, b0, c0,
                     x, src, tgt, d, ilv(r) if cutlass.const_expr(len(r.shape) == 4) else r, dinv, slot,
                     tile_nodes, node_out, dbg, cnt, ilv(save_z), ilv(save_g), save_v, a_zt, t_zt, a_gt, t_gt,
                     w_l, w128_l, v_l, a_l, z_l, r_l, rb_l, cta_layout_vmnk, probe, save_act).launch(
        grid=(num_ctas // CLN * CLN, 1, 1), block=(NTHREADS, 1, 1), cluster=CLUSTER, min_blocks_per_mp=1, stream=stream)
