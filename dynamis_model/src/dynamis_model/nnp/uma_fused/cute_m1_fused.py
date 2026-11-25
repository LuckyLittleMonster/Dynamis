"""CuTe DSL (sm100): m=1 SO(2) chain with the A operand produced on chip.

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
NTHREADS = 416  # 13 warps
W_STAGES, A_STAGES, V_STAGES = 3, 2, 2  # A: 2 rings (even/odd k-tiles) x 2 stages
SUB = 8  # 256 acc cols -> 8 sub-tiles of 32 cols
ACC_COL = 256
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
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def m1_kernel(
    mma: cute.TiledMma,
    tma_w: cute.CopyAtom, mW: cute.Tensor,
    tma_v: cute.CopyAtom, mV: cute.Tensor,
    mX: cute.Tensor, mSrc: cute.Tensor, mTgt: cute.Tensor,
    mD: cute.Tensor, mR: cute.Tensor, mG: cute.Tensor, mOut: cute.Tensor,
    w_smem_layout: cute.ComposedLayout,
    v_smem_layout: cute.ComposedLayout,
    a_tmem_layout: cute.ComposedLayout,
    z_tmem_layout: cute.ComposedLayout,
    probe: cutlass.Constexpr = 0,
):
    """probe (timing experiments only): 1 = skip x gather, 2 = also skip radial."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sW = smem.allocate_tensor(io_dtype, w_smem_layout.outer, 128, w_smem_layout.inner)
    sV = smem.allocate_tensor(io_dtype, v_smem_layout.outer, 128, v_smem_layout.inner)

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
    w_prod, w_cons = pipeline.PipelineTmaUmma.create(
        num_stages=W_STAGES, producer_group=one, consumer_group=one,
        tx_count=w_bytes, barrier_storage=storage.w_mbar.data_ptr()).make_participants()
    v_prod, v_cons = pipeline.PipelineTmaUmma.create(
        num_stages=V_STAGES, producer_group=one, consumer_group=one,
        tx_count=v_bytes, barrier_storage=storage.v_mbar.data_ptr()).make_participants()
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
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one,
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        barrier_storage=storage.acc_mbar.data_ptr()).make_participants()

    tiler = (TILE_M, TILE_N, TILE_K)
    gW = cute.local_tile(mW, tiler, (None, None, None), proj=(None, 1, 1))
    gV = cute.local_tile(mV, tiler, (None, None, None), proj=(None, 1, 1))
    gG = cute.local_tile(mG, tiler, (bidx, None, None), proj=(1, 1, None))
    gO = cute.local_tile(mOut, tiler, (bidx, None, None), proj=(1, 1, None))
    thr = mma.get_slice(0)
    tCgW = thr.partition_B(gW)
    tCgV = thr.partition_B(gV)
    tCrW = mma.make_fragment_B(sW)
    tCrV = mma.make_fragment_B(sV)
    tWsW, tWgW = cpasync.tma_partition(tma_w, 0, cute.make_layout(1),
                                       cute.group_modes(sW, 0, 3), cute.group_modes(tCgW, 0, 3))
    tVsV, tVgV = cpasync.tma_partition(tma_v, 0, cute.make_layout(1),
                                       cute.group_modes(sV, 0, 3), cute.group_modes(tCgV, 0, 3))

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    acc_fake = mma.make_fragment_C(mma.partition_shape_C(tiler[:2]))
    tAcc = cute.make_tensor(tmem_ptr + ACC_COL, acc_fake.layout)

    def ts_operand(layout, col):
        f = mma.make_fragment_A(cute.make_tensor(tmem_ptr, layout.outer))[None, None, None, 0]
        return cute.make_tensor(cute.recast_ptr(tmem_ptr + col, dtype=f.element_type), f.layout)

    tCrA = ts_operand(a_tmem_layout, A_COL)  # K = 256 (4 ring stages x 64)
    tCrZ = ts_operand(z_tmem_layout, 0)      # K = 512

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
    tDtF = st_thr.partition_D(tF32_epi)
    frag_shape = ld_thr.partition_D(tAcc_epi)[None, None, 0].shape
    rAcc = cute.make_rmem_tensor(frag_shape, acc_dtype)
    r16 = cute.make_rmem_tensor(frag_shape, io_dtype)
    r16_32 = cute.recast_tensor(r16, acc_dtype)
    r16_flat = cute.make_tensor(r16.iterator, cute.make_layout(sub_cols))

    num_k1 = cute.size(gV, mode=[3])  # 8
    kblk = cute.size(tCrW, mode=[2])  # 4

    e = bidx * TILE_M + lane
    MMA_WARP = 12

    # ======================= A producers (warps 4-11) =======================
    for grp in cutlass.range_constexpr(2):
        if warp_idx >= 4 + 4 * grp and warp_idx < 8 + 4 * grp:
            a_prod = a0_prod if grp == 0 else a1_prod
            s_node = mSrc[e]
            t_node = mTgt[e]
            for p in cutlass.range_constexpr(2):
                for kt2 in cutlass.range_constexpr(8):
                    kt = 2 * kt2 + grp
                    # K order (W columns permuted on the host to match):
                    # half = kt // 8, 32-channel chunk = (kt % 8) // 2,
                    # pair 0 = rows (M3, M5) [l=1], pair 1 = rows (M4, M6) [l=2]
                    half = kt // 8
                    cch = (kt % 8) // 2
                    pair = kt % 2
                    ra = 0 if pair == 0 else 1
                    rb = ra + 2
                    jb = 1 if pair == 0 else 4
                    je = 4 if pair == 0 else 9
                    node = s_node if half == 0 else t_node
                    dva = [mD[e, LROW[ra] * 9 + j] for j in range(jb, je)]
                    dvb = [mD[e, LROW[rb] * 9 + j] for j in range(jb, je)]
                    rv = cute.local_tile(mR[e, None], (sub_cols,),
                                         ((RADB[ra] * 256 + half * 128) // sub_cols + cch,)).load() \
                        if probe < 2 else rAcc.load()
                    if cutlass.const_expr(probe == 0):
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
                    cute.copy(st_copy, r16_32, tDtF[None, None, A_COL // p32 + slot * 2])
                    r16_flat.store((acc_b * rv).to(io_dtype))
                    cute.copy(st_copy, r16_32, tDtF[None, None, A_COL // p32 + slot * 2 + 1])
                    cute.arch.fence_view_async_tmem_store()
                    a_empty.commit()

    # ======================= TMA + MMA issue (warp 12) =======================
    if warp_idx == MMA_WARP:
        for p in cutlass.range_constexpr(2):
            acc_empty = acc_prod.acquire_and_advance()
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(16):
                w_empty = w_prod.acquire_and_advance()
                cute.copy(tma_w, tWgW[(None, p, kt)], tWsW[(None, w_empty.index)],
                          tma_bar_ptr=w_empty.barrier)
                w_full = w_cons.wait_and_advance()
                a_full = a0_cons.wait_and_advance() if kt % 2 == 0 else a1_cons.wait_and_advance()
                slot = (kt % 2) * A_STAGES + a_full.index
                for kb in cutlass.range_constexpr(kblk):
                    cute.gemm(mma, tAcc, tCrA[(None, None, slot * kblk + kb)],
                              tCrW[(None, None, kb, w_full.index)], tAcc)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                w_full.release()
                a_full.release()
            acc_empty.commit()
        kblk2 = cute.size(tCrV, mode=[2])
        for q in cutlass.range_constexpr(2):
            acc_empty = acc_prod.acquire_and_advance()
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range(num_k1, prefetch_stages=V_STAGES - 1):
                v_empty = v_prod.acquire_and_advance()
                cute.copy(tma_v, tVgV[(None, q, kt)], tVsV[(None, v_empty.index)],
                          tma_bar_ptr=v_empty.barrier)
                v_full = v_cons.wait_and_advance()
                for kb in cutlass.range_constexpr(kblk2):
                    cute.gemm(mma, tAcc, tCrZ[(None, None, kt * kblk2 + kb)],
                              tCrV[(None, None, kb, v_full.index)], tAcc)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                v_full.release()
            acc_empty.commit()

    # ======================= gate -> z, epilogue (warps 0-3) =======================
    if warp_idx < 4:
        for p in cutlass.range_constexpr(2):
            acc_full = acc_cons.wait_and_advance()
            tDgG = ld_thr.partition_D(cute.zipped_divide(thr.partition_C(gG[None, None, p]), epi_tiler))
            for i in cutlass.range_constexpr(SUB):
                cute.copy(ld_copy, tDtAcc[None, None, i], rAcc)
                r16.store((rAcc.load() * tDgG[None, None, i].load()).to(io_dtype))
                cute.copy(st_copy, r16_32, tDtF[None, None, p * SUB + i])
            cute.arch.fence_view_async_tmem_store()
            acc_full.release()
        for q in cutlass.range_constexpr(2):
            acc_full = acc_cons.wait_and_advance()
            tDgO = ld_thr.partition_D(cute.zipped_divide(thr.partition_C(gO[None, None, q]), epi_tiler))
            for i in cutlass.range_constexpr(SUB):
                cute.copy(ld_copy, tDtAcc[None, None, i], rAcc)
                cute.autovec_copy(rAcc, tDgO[None, None, i])
            acc_full.release()

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr)


@cute.jit
def m1_host(x: cute.Tensor, src: cute.Tensor, tgt: cute.Tensor, d: cute.Tensor,
            r: cute.Tensor, w: cute.Tensor, v: cute.Tensor, g: cute.Tensor, out: cute.Tensor,
            probe: cutlass.Constexpr = 0):
    op = tcgen05.MmaF16BF16Op(io_dtype, acc_dtype, MMA_INST, tcgen05.CtaGroup.ONE,
                              tcgen05.OperandSource.TMEM,
                              tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K)
    mma = cute.make_tiled_mma(op)
    tiler = (TILE_M, TILE_N, TILE_K)
    w_l = sm100_utils.make_smem_layout_b(mma, tiler, io_dtype, W_STAGES)
    v_l = sm100_utils.make_smem_layout_b(mma, tiler, io_dtype, V_STAGES)
    a_l = sm100_utils.make_smem_layout_a(mma, (TILE_M, TILE_N, 2 * A_STAGES * TILE_K), io_dtype, 1)
    z_l = sm100_utils.make_smem_layout_a(mma, (TILE_M, TILE_N, 512), io_dtype, 1)
    tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
    tma_w, tw = cute.nvgpu.make_tiled_tma_atom_B(tma_op, w, cute.select(w_l, mode=[0, 1, 2]), tiler, mma)
    tma_v, tv = cute.nvgpu.make_tiled_tma_atom_B(tma_op, v, cute.select(v_l, mode=[0, 1, 2]), tiler, mma)
    grid = (cute.size(out, mode=[0]) // TILE_M, 1, 1)
    m1_kernel(mma, tma_w, tw, tma_v, tv, x, src, tgt, d, r, g, out,
              w_l, v_l, a_l, z_l, probe).launch(grid=grid, block=(NTHREADS, 1, 1))


def w_col_perm():
    """Column order of W1 matching the producer's K order (see m1_kernel)."""
    perm = []
    for kt in range(16):
        half, cch, pair = kt // 8, (kt % 8) // 2, kt % 2
        for row in ((0, 2) if pair == 0 else (1, 3)):
            perm += [row * 256 + half * 128 + cch * 32 + i for i in range(32)]
    return perm
