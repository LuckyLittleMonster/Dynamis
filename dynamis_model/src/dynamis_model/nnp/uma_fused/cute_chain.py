"""CuTe DSL (sm100) building block: one SO(2) m-chain  conv1 -> gate -> conv2.

    h   = A  @ W^T            A [E, K0] fp16, W [N0, K0] fp16      (SS-MMA)
    z   = fp16(h * G)         G [E, N0] fp32 gate (already expanded/sigmoided)
    out = z  @ V^T            V [N1, N0] fp16, out [E, N1] fp32    (TS-MMA, z in TMEM)

One CTA owns a 128-edge tile. TMEM (512 cols):
    cols [0, N0/2)      z, fp16 packed in pairs (A operand of the 2nd MMA)
    cols [256, 512)     fp32 accumulator, reused by every N=256 MMA pass

This is the core of the fused UMA edge kernel (the z intermediate never leaves
TMEM, like P in FlashAttention-4). Phases are serialized in this version.
Constraints: E % 128 == 0, K0 % 64 == 0, N0 in {256, 512}, N1 % 256 == 0.
"""


import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

io_dtype = cutlass.Float16
acc_dtype = cutlass.Float32
TILE_M = 128
TILE_N = 256
TILE_K = 64
MMA_INST = (128, 256, 16)
threads_per_cta = 128
ab_stages = 3
b2_stages = 2
EPI_SUB = 8  # epilogue / transform column sub-tiles per 256-col accumulator
ACC_COL = 256  # TMEM column of the fp32 accumulator


@cute.struct
class SharedStorage:
    ab_mbar: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
    b2_mbar: cute.struct.MemRange[cutlass.Int64, b2_stages * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def chain_kernel(
    mma1: cute.TiledMma,
    mma2: cute.TiledMma,
    tma_a: cute.CopyAtom, mA: cute.Tensor,
    tma_w: cute.CopyAtom, mW: cute.Tensor,
    tma_v: cute.CopyAtom, mV: cute.Tensor,
    mG: cute.Tensor,
    mOut: cute.Tensor,
    a_smem_layout: cute.ComposedLayout,
    w_smem_layout: cute.ComposedLayout,
    v_smem_layout: cute.ComposedLayout,
    z_tmem_layout: cute.ComposedLayout,
    n0_passes: cutlass.Constexpr,
    n1_passes: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sA = smem.allocate_tensor(io_dtype, a_smem_layout.outer, 128, a_smem_layout.inner)
    sW = smem.allocate_tensor(io_dtype, w_smem_layout.outer, 128, w_smem_layout.inner)
    sV = smem.allocate_tensor(io_dtype, v_smem_layout.outer, 128, v_smem_layout.inner)

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=threads_per_cta)
    tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar)
    tmem.allocate(512)
    if warp_idx == 0:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_w)
        cpasync.prefetch_descriptor(tma_v)

    ab_bytes = cute.size_in_bytes(io_dtype, cute.select(a_smem_layout, mode=[0, 1, 2])) \
        + cute.size_in_bytes(io_dtype, cute.select(w_smem_layout, mode=[0, 1, 2]))
    v_bytes = cute.size_in_bytes(io_dtype, cute.select(v_smem_layout, mode=[0, 1, 2]))
    ab_prod, ab_cons = pipeline.PipelineTmaUmma.create(
        num_stages=ab_stages,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=ab_bytes, barrier_storage=storage.ab_mbar.data_ptr(),
    ).make_participants()
    v_prod, v_cons = pipeline.PipelineTmaUmma.create(
        num_stages=b2_stages,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=v_bytes, barrier_storage=storage.b2_mbar.data_ptr(),
    ).make_participants()
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, threads_per_cta),
        barrier_storage=storage.acc_mbar.data_ptr(),
    ).make_participants()

    tiler = (TILE_M, TILE_N, TILE_K)
    # global tiles: A (m, k), W (n0 pass, k), V (n1 pass, k)
    gA = cute.local_tile(mA, tiler, (bidx, None, None), proj=(1, None, 1))
    gW = cute.local_tile(mW, tiler, (None, None, None), proj=(None, 1, 1))
    gV = cute.local_tile(mV, tiler, (None, None, None), proj=(None, 1, 1))
    gG = cute.local_tile(mG, tiler, (bidx, None, None), proj=(1, 1, None))
    gO = cute.local_tile(mOut, tiler, (bidx, None, None), proj=(1, 1, None))

    thr1 = mma1.get_slice(0)
    thr2 = mma2.get_slice(0)
    tCgA = thr1.partition_A(gA)
    tCgW = thr1.partition_B(gW)
    tCgV = thr2.partition_B(gV)
    tCrA = mma1.make_fragment_A(sA)
    tCrW = mma1.make_fragment_B(sW)
    tCrV = mma2.make_fragment_B(sV)

    tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1),
                                       cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
    tWsW, tWgW = cpasync.tma_partition(tma_w, 0, cute.make_layout(1),
                                       cute.group_modes(sW, 0, 3), cute.group_modes(tCgW, 0, 3))
    tVsV, tVgV = cpasync.tma_partition(tma_v, 0, cute.make_layout(1),
                                       cute.group_modes(sV, 0, 3), cute.group_modes(tCgV, 0, 3))

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    acc_shape = mma1.partition_shape_C(tiler[:2])
    acc_fake = mma1.make_fragment_C(acc_shape)
    tAcc = cute.make_tensor(tmem_ptr + ACC_COL, acc_fake.layout)  # (128, 256) fp32

    # z as the A operand of mma2 (fp16 in TMEM, cols [0, N0/2))
    tZ_fake = cute.make_tensor(tmem_ptr, z_tmem_layout.outer)
    tCrZ = mma2.make_fragment_A(tZ_fake)[None, None, None, 0]
    tCrZ = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=tCrZ.element_type), tCrZ.layout)

    # ---- TMEM <-> RMEM copies (one lane per thread) ----
    sub_cols = TILE_N // EPI_SUB  # fp32 columns per sub-tile
    epi_tiler = ((cute.size(tAcc, mode=[0, 0]), cute.size(tAcc, mode=[0, 1]) // EPI_SUB),)
    tAcc_epi = cute.zipped_divide(tAcc, epi_tiler)
    ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(sub_cols)), acc_dtype)
    ld_copy = tcgen05.make_tmem_copy(ld_atom, tAcc_epi[None, 0])
    ld_thr = ld_copy.get_slice(tidx)
    tDtAcc = ld_thr.partition_S(tAcc_epi)

    # fp32-typed view of the z region: (128, N0/2) "accumulator-like" columns
    z_cols_per_sub = sub_cols // 2
    tZ32 = cute.make_tensor(tmem_ptr, acc_fake.layout)  # cols [0, 256)
    tZ32_epi = cute.zipped_divide(tZ32, ((cute.size(tAcc, mode=[0, 0]), z_cols_per_sub),))
    st_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(z_cols_per_sub)), acc_dtype)
    st_copy = tcgen05.make_tmem_copy(st_atom, tZ32_epi[None, 0])
    st_thr = st_copy.get_slice(tidx)
    tDtZ = st_thr.partition_D(tZ32_epi)

    rAcc = cute.make_rmem_tensor(ld_thr.partition_D(tAcc_epi)[None, None, 0].shape, acc_dtype)
    rZ16 = cute.make_rmem_tensor(rAcc.shape, io_dtype)
    rZ32 = cute.recast_tensor(rZ16, acc_dtype)

    num_k0 = cute.size(gA, mode=[2])
    num_k1 = cute.size(gV, mode=[3])
    k_blocks = cute.size(tCrA, mode=[2])

    # ===================== phase 1: h = A W^T, gate, z -> TMEM =====================
    for p in cutlass.range_constexpr(n0_passes):
        if warp_idx == 0:
            acc_empty = acc_prod.acquire_and_advance()
            mma1.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range(num_k0, prefetch_stages=ab_stages - 2):
                ab_empty = ab_prod.acquire_and_advance()
                cute.copy(tma_a, tAgA[(None, kt)], tAsA[(None, ab_empty.index)],
                          tma_bar_ptr=ab_empty.barrier)
                cute.copy(tma_w, tWgW[(None, p, kt)], tWsW[(None, ab_empty.index)],
                          tma_bar_ptr=ab_empty.barrier)
                ab_full = ab_cons.wait_and_advance()
                for kb in cutlass.range_constexpr(k_blocks):
                    c = (None, None, kb, ab_full.index)
                    cute.gemm(mma1, tAcc, tCrA[c], tCrW[c], tAcc)
                    mma1.set(tcgen05.Field.ACCUMULATE, True)
                ab_full.release()
            acc_empty.commit()
        acc_full = acc_cons.wait_and_advance()
        gG_p = cute.zipped_divide(thr1.partition_C(gG[None, None, p]), epi_tiler)
        tDgG = ld_thr.partition_D(gG_p)
        for i in cutlass.range_constexpr(EPI_SUB):
            cute.copy(ld_copy, tDtAcc[None, None, i], rAcc)
            g = tDgG[None, None, i].load()
            rZ16.store((rAcc.load() * g).to(io_dtype))
            cute.copy(st_copy, rZ32, tDtZ[None, None, p * EPI_SUB + i])
        cute.arch.fence_view_async_tmem_store()
        acc_full.release()
        pipeline.sync(barrier_id=2)

    # ===================== phase 2: out = z V^T (A from TMEM) =====================
    k_blocks2 = cute.size(tCrV, mode=[2])
    for q in cutlass.range_constexpr(n1_passes):
        if warp_idx == 0:
            acc_empty = acc_prod.acquire_and_advance()
            mma2.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range(num_k1, prefetch_stages=b2_stages - 1):
                v_empty = v_prod.acquire_and_advance()
                cute.copy(tma_v, tVgV[(None, q, kt)], tVsV[(None, v_empty.index)],
                          tma_bar_ptr=v_empty.barrier)
                v_full = v_cons.wait_and_advance()
                for kb in cutlass.range_constexpr(k_blocks2):
                    cute.gemm(mma2, tAcc, tCrZ[(None, None, kt * k_blocks2 + kb)],
                              tCrV[(None, None, kb, v_full.index)], tAcc)
                    mma2.set(tcgen05.Field.ACCUMULATE, True)
                v_full.release()
            acc_empty.commit()
        acc_full = acc_cons.wait_and_advance()
        gO_q = cute.zipped_divide(thr2.partition_C(gO[None, None, q]), epi_tiler)
        tDgO = ld_thr.partition_D(gO_q)
        for i in cutlass.range_constexpr(EPI_SUB):
            cute.copy(ld_copy, tDtAcc[None, None, i], rAcc)
            cute.autovec_copy(rAcc, tDgO[None, None, i])
        acc_full.release()
        pipeline.sync(barrier_id=2)

    tmem.relinquish_alloc_permit()
    pipeline.sync(barrier_id=1)
    tmem.free(tmem_ptr)


@cute.jit
def chain_host(a: cute.Tensor, w: cute.Tensor, v: cute.Tensor, g: cute.Tensor, out: cute.Tensor):
    def make_mma(a_src):
        op = tcgen05.MmaF16BF16Op(io_dtype, acc_dtype, MMA_INST, tcgen05.CtaGroup.ONE, a_src,
                                  tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K)
        return cute.make_tiled_mma(op)

    mma1 = make_mma(tcgen05.OperandSource.SMEM)
    mma2 = make_mma(tcgen05.OperandSource.TMEM)
    tiler = (TILE_M, TILE_N, TILE_K)
    a_l = sm100_utils.make_smem_layout_a(mma1, tiler, io_dtype, ab_stages)
    w_l = sm100_utils.make_smem_layout_b(mma1, tiler, io_dtype, ab_stages)
    v_l = sm100_utils.make_smem_layout_b(mma2, tiler, io_dtype, b2_stages)
    N0 = cute.size(w, mode=[0])
    z_l = sm100_utils.make_smem_layout_a(mma2, (TILE_M, TILE_N, N0), io_dtype, 1)

    op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
    tma_a, ta = cute.nvgpu.make_tiled_tma_atom_A(op, a, cute.select(a_l, mode=[0, 1, 2]), tiler, mma1)
    tma_w, tw = cute.nvgpu.make_tiled_tma_atom_B(op, w, cute.select(w_l, mode=[0, 1, 2]), tiler, mma1)
    tma_v, tv = cute.nvgpu.make_tiled_tma_atom_B(op, v, cute.select(v_l, mode=[0, 1, 2]), tiler, mma2)

    n0_passes = N0 // TILE_N
    n1_passes = cute.size(v, mode=[0]) // TILE_N
    grid = (cute.size(a, mode=[0]) // TILE_M, 1, 1)
    chain_kernel(mma1, mma2, tma_a, ta, tma_w, tw, tma_v, tv, g, out,
                 a_l, w_l, v_l, z_l, n0_passes, n1_passes).launch(
        grid=grid, block=(threads_per_cta, 1, 1))
