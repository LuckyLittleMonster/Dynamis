"""CuTe DSL (sm100): m=1 chain with tensor-core inverse rotation + node reduction.

Tiles are cut at target-node boundaries on the host (<= 14 targets per tile,
padded to 128 edges). Per M-row R of conv2 (N = 128 per pass) the epilogue
threads write  B_R[c, e] = G_R[e, c]  and the coefficient column
A_R[(slot(e), i), e] = Dinv_env[e, i, Lrow(R)]  to SMEM (MN-major), and the MMA
warp accumulates  Y[(slot, i), c] += A_R @ B_R  in TMEM cols [384, 512).
At the end of the tile Y holds the finished node messages (no partials, no
atomics). TMEM: z [0,256) | conv2 acc [256,384) | Y [384,512).

(based on cute_m1_kouter.py)

Difference to cute_m1_fused.py: A goes to an SMEM ring (SS-MMA) so conv1 runs
once over the full N0 = 512 (TMEM cols [0, 512)); z is converted in place to
FP16 in cols [0, 256); conv2 accumulates N = 256 per pass in cols [256, 512).


For a tile of 128 edges, producer warps compute the conv1 input directly from
the node table (no [E, 4*2C] tensor in DRAM):

    A[e, k] = r[e, rad(k)] * sum_j D[e, Lrow(k), j] * x[node(e, k), j, c(k)]
    k = row*2C + half*C + c,  row in M3..M6  (Lrow = 3, 7, 1, 5; rad = 3, 4, 3, 4)

and write it (fp16) straight into TMEM, where conv1 consumes it as a TS-MMA.
Then gate -> z (fp16, TMEM) -> conv2 (TS-MMA) -> out [E, 4C] fp32.

Warp roles: 0-3 gate/epilogue (lane = edge); 4-7 and 8-11 A producers for
even / odd k-tiles (lane = edge); 12 TMA + MMA issue.
TMEM: z [0,128) | A ring (4 x 64 K) then z [128,256) | fp32 acc [256,512).
Constraints: E % 128 == 0, C == 128, W [512, 1024] (columns permuted with
w_col_perm()), V [512, 512] fp16; x may be fp16 or fp32.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

io_dtype = cutlass.Float16
acc_dtype = cutlass.Float32
TILE_M, TILE_N, TILE_K = 128, 256, 64
MMA_INST = (128, 256, 16)
NTHREADS = 448  # 14 warps
W_STAGES, A_STAGES, V_STAGES = 4, 2, 4  # W/V stages are K=16 slices  # A: 2 SMEM rings (even/odd k-tiles) x 2 stages
SUB = 8  # 256 acc cols -> 8 sub-tiles of 32 cols
ACC_COL = 256
Y_COL = 384
MAX_SLOTS = 14
TILE_KB = 16  # K of one weight (B operand) stage
CLUSTER = (2, 1, 1)
A_COL = 128
C = 128
LROW = (3, 7, 1, 5)
RADB = (3, 4, 3, 4)


@cute.struct
class SharedStorage:
    w_mbar: cute.struct.MemRange[cutlass.Int64, W_STAGES * 2]
    a0_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    a1_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    v_mbar: cute.struct.MemRange[cutlass.Int64, V_STAGES * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    ab3_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    y_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def m1k_kernel(
    mma: cute.TiledMma,
    mma2: cute.TiledMma,
    mma3: cute.TiledMma,
    tma_w: cute.CopyAtom, mW: cute.Tensor,
    tma_v: cute.CopyAtom, mV: cute.Tensor,
    tma_w2: cute.CopyAtom, mW2: cute.Tensor,
    tma_v2: cute.CopyAtom, mV2: cute.Tensor, mG2: cute.Tensor,
    mX: cute.Tensor, mSrc: cute.Tensor, mTgt: cute.Tensor,
    mD: cute.Tensor, mR: cute.Tensor, mG: cute.Tensor, mOut: cute.Tensor,
    mDinv: cute.Tensor, mSlot: cute.Tensor, mTileNodes: cute.Tensor, mNodeOut: cute.Tensor,
    w_smem_layout: cute.ComposedLayout,
    v_smem_layout: cute.ComposedLayout,
    a_smem_layout: cute.ComposedLayout,
    z_tmem_layout: cute.ComposedLayout,
    r_smem_layout: cute.ComposedLayout,
    cta_layout_vmnk: cute.Layout,
    probe: cutlass.Constexpr = 0,
):
    """probe bitmask (timing experiments only): 1 skip x gather, 2 skip radial, 4 skip gate load, 8 skip output store.
Legacy values: 2 -> 1|2, 3 -> 1|2|4, 4 -> 1|2|4|8."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    # cluster of 2 CTAs along M: weight tiles are TMA-multicast to both
    cta_rank = cute.arch.block_idx_in_cluster()
    cl_coord = cta_layout_vmnk.get_flat_coord(cta_rank)
    n_mcast = cute.size(cta_layout_vmnk, mode=[1])
    mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cl_coord, mcast_mode=1)

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sW = smem.allocate_tensor(io_dtype, w_smem_layout.outer, 128, w_smem_layout.inner)
    sV = smem.allocate_tensor(io_dtype, v_smem_layout.outer, 128, v_smem_layout.inner)
    sA = smem.allocate_tensor(io_dtype, a_smem_layout.outer, 128, a_smem_layout.inner)
    sA3 = smem.allocate_tensor(io_dtype, r_smem_layout.outer, 128, r_smem_layout.inner)
    sB3 = smem.allocate_tensor(io_dtype, r_smem_layout.outer, 128, r_smem_layout.inner)

    all_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NTHREADS)
    epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
    tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=all_bar)
    tmem.allocate(512)
    if warp_idx == 0:
        cpasync.prefetch_descriptor(tma_w)
        cpasync.prefetch_descriptor(tma_v)

    w_bytes = cute.size_in_bytes(io_dtype, cute.select(w_smem_layout, mode=[0, 1, 2]))
    v_bytes = cute.size_in_bytes(io_dtype, cute.select(v_smem_layout, mode=[0, 1, 2]))
    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    mc_cons = pipeline.CooperativeGroup(pipeline.Agent.Thread, n_mcast)
    w_pipe = pipeline.PipelineTmaUmma.create(
        num_stages=W_STAGES, producer_group=one, consumer_group=mc_cons,
        tx_count=w_bytes, barrier_storage=storage.w_mbar.data_ptr(),
        cta_layout_vmnk=cta_layout_vmnk)
    v_pipe = pipeline.PipelineTmaUmma.create(
        num_stages=V_STAGES, producer_group=one, consumer_group=mc_cons,
        tx_count=v_bytes, barrier_storage=storage.v_mbar.data_ptr(),
        cta_layout_vmnk=cta_layout_vmnk)
    w_prod, w_cons = w_pipe.make_participants()
    v_prod, v_cons = v_pipe.make_participants()
    a0_prod, a0_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        consumer_group=one,
        barrier_storage=storage.a0_mbar.data_ptr()).make_participants()
    a1_prod, a1_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        consumer_group=one,
        barrier_storage=storage.a1_mbar.data_ptr()).make_participants()
    ab3_prod, ab3_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=1,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        consumer_group=one,
        barrier_storage=storage.ab3_mbar.data_ptr()).make_participants()
    y_prod, y_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one,
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        barrier_storage=storage.y_mbar.data_ptr()).make_participants()
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one,
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        barrier_storage=storage.acc_mbar.data_ptr()).make_participants()

    tiler1 = (TILE_M, 2 * TILE_N, TILE_K)
    tiler = (TILE_M, TILE_N, TILE_K)
    gW = cute.local_tile(mW, (TILE_M, 2 * TILE_N, TILE_KB), (None, None, None), proj=(None, 1, 1))
    gV = cute.local_tile(mV, (TILE_M, 128, TILE_KB), (None, None, None), proj=(None, 1, 1))
    thr = mma.get_slice(0)
    thr2 = mma2.get_slice(0)
    tCgW = thr.partition_B(gW)
    tCgV = thr2.partition_B(gV)
    gW2 = cute.local_tile(mW2, (TILE_M, 2 * TILE_N, TILE_KB), (None, None, None), proj=(None, 1, 1))
    gV2 = cute.local_tile(mV2, (TILE_M, 128, TILE_KB), (None, None, None), proj=(None, 1, 1))
    tCgW2 = thr.partition_B(gW2)
    tCgV2 = thr2.partition_B(gV2)
    tCrW = mma.make_fragment_B(sW)
    tCrV = mma2.make_fragment_B(sV)
    tCrA = mma.make_fragment_A(sA)
    tWsW, tWgW = cpasync.tma_partition(tma_w, cl_coord[1], cute.make_layout(n_mcast),
                                       cute.group_modes(sW, 0, 3), cute.group_modes(tCgW, 0, 3))
    tW2sW, tW2gW = cpasync.tma_partition(tma_w2, cl_coord[1], cute.make_layout(n_mcast),
                                         cute.group_modes(sW, 0, 3), cute.group_modes(tCgW2, 0, 3))
    tV2sV, tV2gV = cpasync.tma_partition(tma_v2, cl_coord[1], cute.make_layout(n_mcast),
                                         cute.group_modes(sV, 0, 3), cute.group_modes(tCgV2, 0, 3))
    tVsV, tVgV = cpasync.tma_partition(tma_v, cl_coord[1], cute.make_layout(n_mcast),
                                       cute.group_modes(sV, 0, 3), cute.group_modes(tCgV, 0, 3))

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    acc1_fake = mma.make_fragment_C(mma.partition_shape_C(tiler1[:2]))
    tAcc1 = cute.make_tensor(tmem_ptr, acc1_fake.layout)  # cols [0, 512)
    acc_fake = mma.make_fragment_C(mma.partition_shape_C(tiler[:2]))  # (128,256) view (z, epi tiling)
    acc2_fake = mma2.make_fragment_C(mma2.partition_shape_C((TILE_M, 128)))
    tAcc2 = cute.make_tensor(tmem_ptr + ACC_COL, acc2_fake.layout)  # conv2 acc, cols [256, 384)
    y_fake = mma3.make_fragment_C(mma3.partition_shape_C((TILE_M, 128)))
    tY = cute.make_tensor(tmem_ptr + Y_COL, y_fake.layout)  # node accumulator, cols [384, 512)
    tAcc = cute.make_tensor(tmem_ptr + ACC_COL, acc_fake.layout)
    tCrA3 = mma3.make_fragment_A(sA3)
    tCrB3 = mma3.make_fragment_B(sB3)
    fz = mma2.make_fragment_A(cute.make_tensor(tmem_ptr, z_tmem_layout.outer))[None, None, None, 0]
    tCrZ = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=fz.element_type), fz.layout)  # K = 512

    # TMEM <-> RMEM, lane = edge
    sub_cols = TILE_N // SUB
    epi_tiler = ((cute.size(tAcc, mode=[0, 0]), cute.size(tAcc, mode=[0, 1]) // SUB),)
    tAcc_epi = cute.zipped_divide(tAcc, epi_tiler)
    ld_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(sub_cols)), acc_dtype),
        tAcc_epi[None, 0])
    p32 = sub_cols // 2
    tF32 = cute.make_tensor(tmem_ptr, acc_fake.layout)  # fp32 view of cols [0, 256)
    tF32_epi = cute.zipped_divide(tF32, ((cute.size(tAcc, mode=[0, 0]), p32),))
    st_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(p32)), acc_dtype),
        tF32_epi[None, 0])

    lane = tidx % 128
    ld_thr = ld_copy.get_slice(lane)
    st_thr = st_copy.get_slice(lane)
    tDtAcc = ld_thr.partition_S(tAcc_epi)
    tAcc1_epi = cute.zipped_divide(tAcc1, epi_tiler)
    tDtAcc1 = ld_thr.partition_S(tAcc1_epi)
    tDtAcc2 = ld_thr.partition_S(cute.zipped_divide(tAcc2, epi_tiler))
    tDtY = ld_thr.partition_S(cute.zipped_divide(tY, epi_tiler))
    tDtF = st_thr.partition_D(tF32_epi)
    frag_shape = ld_thr.partition_D(tAcc_epi)[None, None, 0].shape
    rAcc = cute.make_rmem_tensor(frag_shape, acc_dtype)
    r16 = cute.make_rmem_tensor(frag_shape, io_dtype)
    r16_32 = cute.recast_tensor(r16, acc_dtype)
    r16_flat = cute.make_tensor(r16.iterator, cute.make_layout(sub_cols))

    num_k1 = cute.size(gV, mode=[3])  # 8
    kblk = cute.size(tCrW, mode=[2])  # 4

    MMA_WARP = 12
    TMA_WARP = 13
    num_pairs = cute.size(mOut, mode=[0]) // (TILE_M * 2)
    nctas, _, _ = cute.arch.grid_dim()
    nclusters = nctas // 2
    cluster_id = bidx // 2

    # ======================= A producers (warps 4-11) =======================
    for grp in cutlass.range_constexpr(2):
        if warp_idx >= 4 + 4 * grp and warp_idx < 8 + 4 * grp:
            a_prod = a0_prod if grp == 0 else a1_prod
            for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
                tile = 2 * it + cta_rank
                e = tile * TILE_M + lane
                s_node = mSrc[e]
                t_node = mTgt[e]
                # all Wigner entries this edge needs (rows 3, 1 of l=1; rows 7, 5 of l=2)
                dl1 = {lr: [mD[e, lr * 9 + j] for j in range(1, 4)] for lr in (3, 1)}
                dl2 = {lr: [mD[e, lr * 9 + j] for j in range(4, 9)] for lr in (7, 5, 8, 4)}

                def rad_chunk(kt_):
                    h_, c_, pr_ = kt_ // 8, (kt_ % 8) // 2, kt_ % 2
                    return cute.local_tile(mR[e, None], (sub_cols,),
                                           ((RADB[pr_] * 256 + h_ * 128) // sub_cols + c_,)).load().to(acc_dtype)

                rv_next = rad_chunk(grp) if (probe & 2) == 0 else rAcc.load()
                for kt2 in cutlass.range_constexpr(8):
                    kt = 2 * kt2 + grp
                    half = kt // 8
                    cch = (kt % 8) // 2
                    pair = kt % 2
                    ra = 0 if pair == 0 else 1
                    rb = ra + 2
                    jb = 1 if pair == 0 else 4
                    je = 4 if pair == 0 else 9
                    node = s_node if half == 0 else t_node
                    dva = dl1[LROW[ra]] if pair == 0 else dl2[LROW[ra]]
                    dvb = dl1[LROW[rb]] if pair == 0 else dl2[LROW[rb]]
                    rv = rv_next
                    if cutlass.const_expr(kt2 < 7 and (probe & 2) == 0):
                        rv_next = rad_chunk(kt + 2)
                    if cutlass.const_expr((probe & 1) == 0):
                        xv = cute.local_tile(mX[node, jb, None], (sub_cols,), (cch,)).load().to(acc_dtype)
                        acc_a = dva[0] * xv
                        acc_b = dvb[0] * xv
                        for jj in cutlass.range_constexpr(1, je - jb):
                            xv = cute.local_tile(mX[node, jb + jj, None], (sub_cols,), (cch,)).load().to(acc_dtype)
                            acc_a = acc_a + dva[jj] * xv
                            acc_b = acc_b + dvb[jj] * xv
                    else:
                        acc_a = dva[0] * rv
                        acc_b = dvb[0] * rv
                    a_empty = a_prod.acquire_and_advance()
                    slot = grp * A_STAGES + a_empty.index
                    r16_flat.store((acc_a * rv).to(io_dtype))
                    for q16 in cutlass.range_constexpr(2):
                        cute.autovec_copy(cute.local_tile(r16_flat, (16,), (q16,)),
                                          sA[((lane, None), 0, q16, slot)])
                    r16_flat.store((acc_b * rv).to(io_dtype))
                    for q16 in cutlass.range_constexpr(2):
                        cute.autovec_copy(cute.local_tile(r16_flat, (16,), (q16,)),
                                          sA[((lane, None), 0, 2 + q16, slot)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    a_empty.commit()
                # ---- m=2 chain: rows (M7, M8) = L (8, 4), l=2, radial block 5 ----
                for kt2 in cutlass.range_constexpr(4):
                    kt = 2 * kt2 + grp
                    half = kt // 4
                    cch = kt % 4
                    node = s_node if half == 0 else t_node
                    dva = dl2[8]
                    dvb = dl2[4]
                    rv = cute.local_tile(mR[e, None], (sub_cols,),
                                         ((5 * 256 + half * 128) // sub_cols + cch,)).load().to(acc_dtype)
                    xv = cute.local_tile(mX[node, 4, None], (sub_cols,), (cch,)).load().to(acc_dtype)
                    acc_a = dva[0] * xv
                    acc_b = dvb[0] * xv
                    for jj in cutlass.range_constexpr(1, 5):
                        xv = cute.local_tile(mX[node, 4 + jj, None], (sub_cols,), (cch,)).load().to(acc_dtype)
                        acc_a = acc_a + dva[jj] * xv
                        acc_b = acc_b + dvb[jj] * xv
                    a_empty = a_prod.acquire_and_advance()
                    slot = grp * A_STAGES + a_empty.index
                    r16_flat.store((acc_a * rv).to(io_dtype))
                    for q16 in cutlass.range_constexpr(2):
                        cute.autovec_copy(cute.local_tile(r16_flat, (16,), (q16,)),
                                          sA[((lane, None), 0, q16, slot)])
                    r16_flat.store((acc_b * rv).to(io_dtype))
                    for q16 in cutlass.range_constexpr(2):
                        cute.autovec_copy(cute.local_tile(r16_flat, (16,), (q16,)),
                                          sA[((lane, None), 0, 2 + q16, slot)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    a_empty.commit()

    # ======================= TMA issue (warp 13) =======================
    if warp_idx == TMA_WARP:
        n_kw = cute.size(gW, mode=[3])  # 64 K=16 slices of W
        n_kv = cute.size(gV, mode=[3])  # 32 K=16 slices of V
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            for kw in cutlass.range(n_kw):
                w_empty = w_prod.acquire_and_advance()
                cute.copy(tma_w, tWgW[(None, 0, kw)], tWsW[(None, w_empty.index)],
                          tma_bar_ptr=w_empty.barrier, mcast_mask=mcast_mask)
            for q in cutlass.range_constexpr(4):
                for kv in cutlass.range(n_kv):
                    v_empty = v_prod.acquire_and_advance()
                    cute.copy(tma_v, tVgV[(None, q, kv)], tVsV[(None, v_empty.index)],
                              tma_bar_ptr=v_empty.barrier, mcast_mask=mcast_mask)
            for kw in cutlass.range(cute.size(gW2, mode=[3])):
                w_empty = w_prod.acquire_and_advance()
                cute.copy(tma_w2, tW2gW[(None, 0, kw)], tW2sW[(None, w_empty.index)],
                          tma_bar_ptr=w_empty.barrier, mcast_mask=mcast_mask)
            for q in cutlass.range_constexpr(2):
                for kv in cutlass.range(cute.size(gV2, mode=[3])):
                    v_empty = v_prod.acquire_and_advance()
                    cute.copy(tma_v2, tV2gV[(None, q, kv)], tV2sV[(None, v_empty.index)],
                              tma_bar_ptr=v_empty.barrier, mcast_mask=mcast_mask)
        w_prod.tail()
        v_prod.tail()

    # ======================= MMA issue (warp 12) =======================
    if warp_idx == MMA_WARP:
        n_kv2 = cute.size(gV, mode=[3])
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            y_empty = y_prod.acquire_and_advance()
            acc_empty = acc_prod.acquire_and_advance()
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(16):
                a_full = a0_cons.wait_and_advance() if kt % 2 == 0 else a1_cons.wait_and_advance()
                slot = (kt % 2) * A_STAGES + a_full.index
                for kb in cutlass.range_constexpr(TILE_K // TILE_KB):
                    w_full = w_cons.wait_and_advance()
                    cute.gemm(mma, tAcc1, tCrA[(None, None, kb, slot)],
                              tCrW[(None, None, 0, w_full.index)], tAcc1)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                    w_full.release()
                a_full.release()
            acc_empty.commit()
            # z (written in place by warps 0-3) is complete once acc is released
            for q in cutlass.range_constexpr(4):
                acc_empty = acc_prod.acquire_and_advance()
                mma2.set(tcgen05.Field.ACCUMULATE, False)
                for kv in cutlass.range(n_kv2):
                    v_full = v_cons.wait_and_advance()
                    cute.gemm(mma2, tAcc2, tCrZ[(None, None, kv)],
                              tCrV[(None, None, 0, v_full.index)], tAcc2)
                    mma2.set(tcgen05.Field.ACCUMULATE, True)
                    v_full.release()
                acc_empty.commit()
                # reduction: Y += A_q @ B_q  (operands written by the epilogue)
                ab3_full = ab3_cons.wait_and_advance()
                mma3.set(tcgen05.Field.ACCUMULATE, q > 0)
                for kb in cutlass.range_constexpr(cute.size(tCrA3, mode=[2])):
                    cute.gemm(mma3, tY, tCrA3[(None, None, kb, 0)], tCrB3[(None, None, kb, 0)], tY)
                    mma3.set(tcgen05.Field.ACCUMULATE, True)
                ab3_full.release()
            # ---- m=2 chain ----
            tAcc1h = cute.make_tensor(tmem_ptr, acc_fake.layout)  # cols [0, 256)
            acc_empty = acc_prod.acquire_and_advance()
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(8):
                a_full = a0_cons.wait_and_advance() if kt % 2 == 0 else a1_cons.wait_and_advance()
                slot = (kt % 2) * A_STAGES + a_full.index
                for kb in cutlass.range_constexpr(TILE_K // TILE_KB):
                    w_full = w_cons.wait_and_advance()
                    bfr = tCrW[(None, None, 0, w_full.index)]
                    bhalf = cute.make_tensor(bfr.iterator, cute.make_layout((1, 1), stride=(0, 0)))
                    cute.gemm(mma, tAcc1h, tCrA[(None, None, kb, slot)], bhalf, tAcc1h)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                    w_full.release()
                a_full.release()
            acc_empty.commit()
            for q in cutlass.range_constexpr(2):
                acc_empty = acc_prod.acquire_and_advance()
                mma2.set(tcgen05.Field.ACCUMULATE, False)
                for kv in cutlass.range(cute.size(gV2, mode=[3])):
                    v_full = v_cons.wait_and_advance()
                    cute.gemm(mma2, tAcc2, tCrZ[(None, None, kv)],
                              tCrV[(None, None, 0, v_full.index)], tAcc2)
                    mma2.set(tcgen05.Field.ACCUMULATE, True)
                    v_full.release()
                acc_empty.commit()
                ab3_full = ab3_cons.wait_and_advance()
                mma3.set(tcgen05.Field.ACCUMULATE, True)
                for kb in cutlass.range_constexpr(cute.size(tCrA3, mode=[2])):
                    cute.gemm(mma3, tY, tCrA3[(None, None, kb, 0)], tCrB3[(None, None, kb, 0)], tY)
                ab3_full.release()
            y_empty.commit()

    # ======================= gate -> z, epilogue (warps 0-3) =======================
    if warp_idx < 4:
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            tile = 2 * it + cta_rank
            for p in cutlass.range_constexpr(1):
                acc_full = acc_cons.wait_and_advance()
                tDgG = ld_thr.partition_D(cute.zipped_divide(thr.partition_C(cute.local_tile(mG, tiler1, (tile, None, None), proj=(1, 1, None))[None, None, 0]), epi_tiler))
                g_next = tDgG[None, None, 0].load()
                for i in cutlass.range_constexpr(2 * SUB):
                    g_cur = g_next
                    if cutlass.const_expr(i + 1 < 2 * SUB and (probe & 4) == 0):
                        g_next = tDgG[None, None, i + 1].load()  # prefetch next gate sub-tile
                    cute.copy(ld_copy, tDtAcc1[None, None, i], rAcc)
                    if cutlass.const_expr((probe & 4) != 0):
                        r16.store(rAcc.load().to(io_dtype))
                    else:
                        r16.store((rAcc.load() * g_cur).to(io_dtype))
                    cute.copy(st_copy, r16_32, tDtF[None, None, i])
                cute.arch.fence_view_async_tmem_store()
                acc_full.release()
            e = tile * TILE_M + lane
            slot_base = mSlot[e] * 9
            dinv = {}
            for lr in (3, 1):
                for i_ in (1, 2, 3):
                    dinv[(i_, lr)] = mDinv[e, i_ * 9 + lr].to(io_dtype)
            for lr in (7, 5, 8, 4):
                for i_ in (4, 5, 6, 7, 8):
                    dinv[(i_, lr)] = mDinv[e, i_ * 9 + lr].to(io_dtype)
            zero16 = cutlass.Float16(0.0)
            r16c = cute.make_rmem_tensor(cute.make_layout(16), io_dtype)
            kk = lane % 16
            kb_ = lane // 16
            for q in cutlass.range_constexpr(4):
                lr = LROW[q]
                rows = (1, 2, 3) if lr <= 3 else (4, 5, 6, 7, 8)
                acc_full = acc_cons.wait_and_advance()
                ab3_empty = ab3_prod.acquire_and_advance()
                # B_q[c, e] = G_q[e, c]  (column e, MN-major: c contiguous)
                for sb in cutlass.range_constexpr(4):
                    cute.copy(ld_copy, tDtAcc2[None, None, sb], rAcc)
                    r16_flat.store(rAcc.load().to(io_dtype))
                    for h in cutlass.range_constexpr(2):
                        c0 = sb * sub_cols + h * 16
                        cute.autovec_copy(cute.local_tile(r16_flat, (16,), (h,)),
                                          cute.local_tile(sB3[(((None, c0 // 64), kk), 0, kb_, 0)], (16,), ((c0 % 64) // 16,)))
                acc_full.release()
                # A_q[(slot, i), e] = Dinv_env[e, i, Lrow(q)]: zero the column once per
                # tile, then rewrite only the (<= 2) 16-row chunks holding rows slot*9+1..8
                if cutlass.const_expr(q == 0):
                    for j in cutlass.range_constexpr(16):
                        r16c[j] = zero16
                    for h in cutlass.range_constexpr(8):
                        cute.autovec_copy(r16c, cute.local_tile(
                            sA3[(((None, h // 4), kk), 0, kb_, 0)], (16,), (h % 4,)))
                for hh in cutlass.range_constexpr(2):
                    h = (slot_base + 1) // 16 + hh * ((slot_base + 8) // 16 - (slot_base + 1) // 16)
                    for j in cutlass.range_constexpr(16):
                        v = zero16
                        for i_ in rows:
                            v = cutlass.select_(slot_base + i_ == h * 16 + j, dinv[(i_, lr)], v)
                        r16c[j] = v
                    cute.autovec_copy(r16c, cute.local_tile(
                        sA3[(((None, h // 4), kk), 0, kb_, 0)], (16,), (h % 4,)))
                cute.arch.fence_proxy("async.shared", space="cta")
                ab3_empty.commit()
            # ---- m=2: gate (l=2 for both rows) -> z2 in place, then 2 reduction passes ----
            acc_full = acc_cons.wait_and_advance()
            tDgG2 = ld_thr.partition_D(cute.zipped_divide(thr.partition_C(cute.local_tile(mG2, tiler, (tile, None, None), proj=(1, 1, None))[None, None, 0]), epi_tiler))
            for i in cutlass.range_constexpr(SUB):
                cute.copy(ld_copy, tDtAcc1[None, None, i], rAcc)
                if cutlass.const_expr((probe & 4) != 0):
                    r16.store(rAcc.load().to(io_dtype))
                else:
                    r16.store((rAcc.load() * tDgG2[None, None, i].load()).to(io_dtype))
                cute.copy(st_copy, r16_32, tDtF[None, None, i])
            cute.arch.fence_view_async_tmem_store()
            acc_full.release()
            for q in cutlass.range_constexpr(2):
                lr = 8 if q == 0 else 4
                rows = (4, 5, 6, 7, 8)
                acc_full = acc_cons.wait_and_advance()
                ab3_empty = ab3_prod.acquire_and_advance()
                for sb in cutlass.range_constexpr(4):
                    cute.copy(ld_copy, tDtAcc2[None, None, sb], rAcc)
                    r16_flat.store(rAcc.load().to(io_dtype))
                    for h in cutlass.range_constexpr(2):
                        c0 = sb * sub_cols + h * 16
                        cute.autovec_copy(cute.local_tile(r16_flat, (16,), (h,)),
                                          cute.local_tile(sB3[(((None, c0 // 64), kk), 0, kb_, 0)], (16,), ((c0 % 64) // 16,)))
                acc_full.release()
                for hh in cutlass.range_constexpr(2):
                    h = (slot_base + 1) // 16 + hh * ((slot_base + 8) // 16 - (slot_base + 1) // 16)
                    for j in cutlass.range_constexpr(16):
                        v = zero16
                        for i_ in rows:
                            v = cutlass.select_(slot_base + i_ == h * 16 + j, dinv[(i_, lr)], v)
                        r16c[j] = v
                    cute.autovec_copy(r16c, cute.local_tile(
                        sA3[(((None, h // 4), kk), 0, kb_, 0)], (16,), (h % 4,)))
                cute.arch.fence_proxy("async.shared", space="cta")
                ab3_empty.commit()
            # finished node messages: lane m = (slot, i)
            y_full = y_cons.wait_and_advance()
            slot_m = lane // 9
            i_m = lane % 9
            valid = lane < 9 * MAX_SLOTS
            node = mTileNodes[tile, cutlass.select_(valid, slot_m, 0)]
            for sb in cutlass.range_constexpr(4):
                cute.copy(ld_copy, tDtY[None, None, sb], rAcc)
                if valid and node >= 0:
                    cute.autovec_copy(rAcc, cute.local_tile(mNodeOut[node, i_m, None], (sub_cols,), (sb,)))
            y_full.release()

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr)


@cute.jit
def m1tc_host(x: cute.Tensor, src: cute.Tensor, tgt: cute.Tensor, d: cute.Tensor,
              r: cute.Tensor, w: cute.Tensor, v: cute.Tensor, g: cute.Tensor, out: cute.Tensor,
              w2: cute.Tensor, v2: cute.Tensor, g2: cute.Tensor,
              dinv: cute.Tensor, slot: cute.Tensor, tile_nodes: cute.Tensor, node_out: cute.Tensor,
              num_ctas: cutlass.Int32, probe: cutlass.Constexpr = 0):
    probe = {2: 3, 3: 7, 4: 15}.get(probe, probe) if probe < 5 else probe
    def make(a_src, n, am=tcgen05.OperandMajorMode.K, bm=tcgen05.OperandMajorMode.K):
        return cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            io_dtype, acc_dtype, (128, n, 16), tcgen05.CtaGroup.ONE, a_src, am, bm))

    mma = make(tcgen05.OperandSource.SMEM, 256)
    mma2 = make(tcgen05.OperandSource.TMEM, 128)
    mma3 = make(tcgen05.OperandSource.SMEM, 128, tcgen05.OperandMajorMode.MN, tcgen05.OperandMajorMode.MN)
    tiler1 = (TILE_M, 2 * TILE_N, TILE_K)
    w_l = sm100_utils.make_smem_layout_b(mma, (TILE_M, 2 * TILE_N, TILE_KB), io_dtype, W_STAGES)
    a_l = sm100_utils.make_smem_layout_a(mma, tiler1, io_dtype, 2 * A_STAGES)
    v_l = sm100_utils.make_smem_layout_b(mma2, (TILE_M, 128, TILE_KB), io_dtype, V_STAGES)
    z_l = sm100_utils.make_smem_layout_a(mma2, (TILE_M, 128, 512), io_dtype, 1)
    r_l = sm100_utils.make_smem_layout_a(mma3, (TILE_M, 128, 128), io_dtype, 1)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER), (mma.thr_id,))
    tma_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
    tma_w, tw = cute.nvgpu.make_tiled_tma_atom_B(tma_op, w, cute.select(w_l, mode=[0, 1, 2]),
                                                 (TILE_M, 2 * TILE_N, TILE_KB), mma, cta_layout_vmnk.shape)
    tma_v, tv = cute.nvgpu.make_tiled_tma_atom_B(tma_op, v, cute.select(v_l, mode=[0, 1, 2]),
                                                 (TILE_M, 128, TILE_KB), mma2, cta_layout_vmnk.shape)
    tma_w2, tw2 = cute.nvgpu.make_tiled_tma_atom_B(tma_op, w2, cute.select(w_l, mode=[0, 1, 2]),
                                                   (TILE_M, 2 * TILE_N, TILE_KB), mma, cta_layout_vmnk.shape)
    tma_v2, tv2 = cute.nvgpu.make_tiled_tma_atom_B(tma_op, v2, cute.select(v_l, mode=[0, 1, 2]),
                                                   (TILE_M, 128, TILE_KB), mma2, cta_layout_vmnk.shape)
    grid = (num_ctas // 2 * 2, 1, 1)
    m1k_kernel(mma, mma2, mma3, tma_w, tw, tma_v, tv, tma_w2, tw2, tma_v2, tv2, g2, x, src, tgt, d, r, g, out,
               dinv, slot, tile_nodes, node_out,
               w_l, v_l, a_l, z_l, r_l, cta_layout_vmnk, probe).launch(
        grid=grid, block=(NTHREADS, 1, 1), cluster=CLUSTER)


def w_col_perm():
    """Column order of W1 matching the producer's K order (see m1_kernel)."""
    perm = []
    for kt in range(16):
        half, cch, pair = kt // 8, (kt % 8) // 2, kt % 2
        for row in ((0, 2) if pair == 0 else (1, 3)):
            perm += [row * 256 + half * 128 + cch * 32 + i for i in range(32)]
    return perm
