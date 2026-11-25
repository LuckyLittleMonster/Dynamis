"""CuTe DSL (sm100) K01 = K0 rotation fused into K1 conv1 (NOTES_K01.md, design FR).

Per 128-edge packed tile, 6 conv1 passes of N = 256 (acc double-buffered in TMEM cols 0 / 256):
    P0 gate  A_m0 (k-tiles 0-11)  W0[0:256]          +b0, sigmoid -> save_g cols 0-255
    P1 z0a   A_m0                 W0[256:512]        +b0          -> save_z cols 0-255
    P2 z0b   A_m0                 W0[512:640] + 0pad +b0          -> save_z cols 256-383 (first 128 acc cols)
    P3 m1re  A_m1 (k-tiles 12-27) W1[0:256]                       -> save_z cols 384-639
    P4 m1im  A_m1                 W1[256:512]                     -> save_z cols 640-895
    P5 m2    A_m2 (k-tiles 28-35) W2                              -> save_z cols 896-1151
A k-tile (128 edges x 64 ch, A col = M*256 + side*128 + c) is produced on chip from R (FP16 radial [Ep,1536], written
by K0r probe 8 / rad_gemm), x [N,9,128] FP16 and D [Ep,81] fp32 exactly like K0r phase 2 (same fp32 order), stored
into the SMEM A ring (SW128 K-major) and consumed by SS MMAs; W tiles (256 x 64) by TMA from the host-arranged Wflat.
Warps: 0-3 epilogue (lane = edge), 4-11 producers (lane = (edge, 8 ch)), 12 MMA, 13 TMA, 14-15 idle.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
import os as _os

import cuda.bindings.driver as cuda

io_dtype = cutlass.Float16
acc_dtype = cutlass.Float32
TILE_M, TILE_N, TILE_K, TILE_KB = 128, 256, 64, 16
NTHREADS = 512
MMA_WARP, TMA_WARP = 12, 13
W_STAGES = int(_os.environ.get("K01_WST", "2"))
A_STAGES = int(_os.environ.get("K01_AST", "4"))
R_STAGES = int(_os.environ.get("K01_RST", "3"))   # R chunks (128 x 64 FP16) by TMA (warp 14)
R_TMA_WARP = 14
IB = int(_os.environ.get("K01_IB", "4"))   # edges per load batch in a producer step
SUBW = int(_os.environ.get("K01_SUBW", "16"))   # epilogue TMEM load width (cols)
REGS_ENTRY = 128
REGS_PROD = int(_os.environ.get("K01_RPROD", "168"))
REGS_EPI = 128
REGS_OTH = REGS_ENTRY - 2 * (REGS_PROD - REGS_ENTRY)   # 256*(P-128) + 128*(O-128) = 0
CP_EVICT_LAST = 0x14F0000000000000

# M-row -> (radial row q, Wigner row Lr, l columns) (same as k0r_cute)
_L0, _L1, _L2 = (0,), (1, 2, 3), (4, 5, 6, 7, 8)
M_INFO = ((0, 0, _L0), (1, 2, _L1), (2, 6, _L2), (3, 3, _L1), (4, 7, _L2), (3, 1, _L1), (4, 5, _L2),
          (5, 8, _L2), (5, 4, _L2))
# pass -> (first M row, number of M rows, dst (0 = g, 1 = z), dst col, valid cols, sigmoid)
# pass = (first M row, #M rows, TMEM regions (256 cols each; 2 = N 512 as two N=256 MMAs per k-block),
#         per-region output (dst 0 = g / 1 = z, dst col, valid cols, sigmoid), bias offset, first W row in the m-block matrix)
PLAN = int(_os.environ.get("K01_PLAN", "1"))
if PLAN == 0:   # 6 passes of N=256 (A_m0 x3, A_m1 x2), acc double-buffered
    PASSES = ((0, 3, (0,), ((0, 0, 256, 1),), 0, 0), (0, 3, (1,), ((1, 0, 256, 0),), 256, 256),
              (0, 3, (0,), ((1, 256, 128, 0),), 512, 512), (3, 4, (1,), ((1, 384, 256, 0),), 768, 0),
              (3, 4, (0,), ((1, 640, 256, 0),), 1024, 256), (7, 2, (1,), ((1, 896, 256, 0),), 1280, 0))
else:           # 4 passes: m0 N=512 (gate + z0a), m0 N=256 (z0b + pad), m1 N=512, m2 N=256 (A_m0 x2, A_m1 x1)
    PASSES = ((0, 3, (0, 1), ((0, 0, 256, 1), (1, 0, 256, 0)), 0, 0), (0, 3, (0,), ((1, 256, 128, 0),), 512, 512),
              (3, 4, (0, 1), ((1, 384, 256, 0), (1, 640, 256, 0)), 768, 0), (7, 2, (1,), ((1, 896, 256, 0),), 1280, 0))
_GRP = {0: ((0,), (1,), (2,)), 3: ((3, 5), (4, 6)), 7: ((7, 8),)}
# k-tile order inside a pass: for grp (M rows sharing the x rows and radial row q): for (side, c64): for M in grp
GROUPS_P = tuple(_GRP[pp[0]] for pp in PASSES)
KT_ORDER = [[(M, sc) for grp in GROUPS_P[p] for sc in range(4) for M in grp] for p in range(len(PASSES))]
NKT = sum(len(KT_ORDER[p]) * len(PASSES[p][2]) for p in range(len(PASSES)))   # W tiles per tile (76)


def set_regs(n):
    if n < REGS_ENTRY:
        cute.arch.setmaxregister_decrease(n)
    elif n > REGS_ENTRY:
        cute.arch.setmaxregister_increase(n)


@cute.struct
class SharedStorage:
    w_mbar: cute.struct.MemRange[cutlass.Int64, W_STAGES * 2]
    a_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    r_mbar: cute.struct.MemRange[cutlass.Int64, R_STAGES * 2]
    acc0_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    acc1_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def k01_kernel(
    mma: cute.TiledMma, tma_w: cute.CopyAtom, mW: cute.Tensor,
    tma_r: cute.CopyAtom, mRt: cute.Tensor, mR: cute.Tensor, mSrc: cute.Tensor, mTgt: cute.Tensor, mD: cute.Tensor, mX: cute.Tensor,
    mBias: cute.Tensor, mZ: cute.Tensor, mG: cute.Tensor, mCnt: cute.Tensor,
    w_smem_layout: cute.ComposedLayout, a_smem_layout: cute.ComposedLayout, cta_layout_vmnk: cute.Layout,
    probe: cutlass.Constexpr = 0,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    cl_coord = cta_layout_vmnk.get_flat_coord(0)
    mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cl_coord, mcast_mode=1)

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sW = smem.allocate_tensor(io_dtype, w_smem_layout.outer, 128, w_smem_layout.inner)
    sA = smem.allocate_tensor(io_dtype, a_smem_layout.outer, 128, a_smem_layout.inner)
    sRr = smem.allocate_tensor(io_dtype, cute.make_layout((128, 64, R_STAGES), stride=(64, 1, 8192)), 128)

    all_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NTHREADS)
    tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=all_bar)
    tmem.allocate(512)

    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    g256 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 256)
    w_bytes = cute.size_in_bytes(io_dtype, cute.select(w_smem_layout, mode=[0, 1, 2]))
    w_prod, w_cons = pipeline.PipelineTmaUmma.create(
        num_stages=W_STAGES, producer_group=one, consumer_group=one, tx_count=w_bytes,
        barrier_storage=storage.w_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    a_prod, a_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES, producer_group=g256, consumer_group=one,
        barrier_storage=storage.a_mbar.data_ptr()).make_participants()
    g8w = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8)   # PipelineTmaAsync: one arrive per consumer WARP
    r_prod, r_cons = pipeline.PipelineTmaAsync.create(
        num_stages=R_STAGES, producer_group=one, consumer_group=g8w, tx_count=128 * 64 * 2,
        barrier_storage=storage.r_mbar.data_ptr()).make_participants()
    acc0_prod, acc0_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=g128,
        barrier_storage=storage.acc0_mbar.data_ptr()).make_participants()
    acc1_prod, acc1_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=g128,
        barrier_storage=storage.acc1_mbar.data_ptr()).make_participants()

    thr = mma.get_slice(0)
    gW = cute.local_tile(mW, (TILE_M, TILE_N, TILE_K), (None, None, None), proj=(None, 1, 1))
    sW_, gW_ = cpasync.tma_partition(tma_w, cl_coord[1], cute.make_layout(1),
                                     cute.group_modes(sW, 0, 3), cute.group_modes(thr.partition_B(gW), 0, 3))
    tCrW = mma.make_fragment_B(sW)
    tCrA = mma.make_fragment_A(sA)

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    lN = mma.make_fragment_C(mma.partition_shape_C((TILE_M, TILE_N))).layout
    l512 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 2 * TILE_N))).layout
    tAcc512 = cute.make_tensor(tmem_ptr, l512)
    tAccB = [cute.make_tensor(tmem_ptr, lN), cute.make_tensor(tmem_ptr + 256, lN)]

    epi_tiler = ((TILE_M, SUBW),)
    ld_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(SUBW)), acc_dtype),
        cute.zipped_divide(tAcc512, epi_tiler)[None, 0])
    lane = tidx % 128
    ld_thr = ld_copy.get_slice(lane)
    tD512 = ld_thr.partition_S(cute.zipped_divide(tAcc512, epi_tiler))
    frag_shape = ld_thr.partition_D(cute.zipped_divide(tAcc512, epi_tiler))[None, None, 0].shape

    num_tiles = cutlass.min(mCnt[0], cute.size(mSrc, mode=[0]) // TILE_M)
    nctas, _, _ = cute.arch.grid_dim()

    # ======================= producers (warps 4-11): A k-tiles -> SMEM ring =======================
    # lane: c8 = l32 % 8 (8 channels), edge = pw * 16 + i * 4 + l32 // 8 (i = 0..3) -> 4 edges x 128 B per instruction
    if warp_idx >= 4 and warp_idx < 12:
        set_regs(REGS_PROD)
        pw = warp_idx - 4
        l32 = tidx % 32
        c8 = l32 % 8
        o8 = cute.make_rmem_tensor(cute.make_layout(8), io_dtype)
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            ees = [tile * TILE_M + pw * 16 + i * 4 + l32 // 8 for i in range(4)]
            nodes = [[mSrc[ee] for ee in ees], [mTgt[ee] for ee in ees]]
            for p in cutlass.range_constexpr(len(PASSES)):
                for grp in GROUPS_P[p]:                         # M rows sharing x (and radial row q)
                    ls = M_INFO[grp[0]][2]
                    q = M_INFO[grp[0]][0]
                    for sc in cutlass.range_constexpr(4):      # (side, c64)
                        side = sc // 2
                        ch = (sc % 2) * 64 + c8 * 8
                        stages = [a_prod.acquire_and_advance() for _ in grp]
                        r_full = r_cons.wait_and_advance()
                        if cutlass.const_expr(probe & 1):
                            o8.fill(0.0)
                            for st in stages:
                                for i in cutlass.range_constexpr(4):
                                    el = pw * 16 + i * 4 + l32 // 8
                                    kb = (c8 * 8) // TILE_KB
                                    cute.autovec_copy(o8, cute.local_tile(sA[((el, None), 0, kb, st.index)], (8,),
                                                                          ((c8 * 8 % TILE_KB) // 8,)))
                        else:
                            # loads first (IB edges at a time: all l, radial, D), then math + SMEM stores
                            for ib in cutlass.range_constexpr(4 // IB):
                                xs, rs, ds = [], [], []
                                for i in cutlass.range_constexpr(ib * IB, ib * IB + IB):
                                    node = nodes[side][i]
                                    if cutlass.const_expr(probe & 2):      # probe: x from the tile's first edge row of R
                                        xs.append([cute.local_tile(mR[tile * TILE_M, None], (8,), (c8 + l,)).load() for l in ls])
                                    else:
                                        xs.append([cute.local_tile(mX[node, l, None], (8,), (ch // 8,)).load() for l in ls])
                                    el = pw * 16 + i * 4 + l32 // 8
                                    rs.append(cute.local_tile(sRr[el, None, r_full.index], (8,), (c8,)).load())
                                    if cutlass.const_expr(probe & 4):      # probe: D from one address per tile
                                        ds.append([[mD[tile * TILE_M, M_INFO[M][1] * 9 + l] for l in ls] for M in grp])
                                    else:
                                        ds.append([[mD[ees[i], M_INFO[M][1] * 9 + l] for l in ls] for M in grp])
                                for gi, st in enumerate(stages):
                                    for ii in cutlass.range_constexpr(IB):
                                        i = ib * IB + ii
                                        el = pw * 16 + i * 4 + l32 // 8
                                        y = None
                                        for jj, xv in enumerate(xs[ii]):
                                            xf = xv.to(acc_dtype)
                                            dv = ds[ii][gi][jj]
                                            y = dv * xf if y is None else y + dv * xf
                                        o8.store((y * rs[ii].to(acc_dtype)).to(io_dtype))
                                        kb = (c8 * 8) // TILE_KB
                                        cute.autovec_copy(o8, cute.local_tile(sA[((el, None), 0, kb, st.index)], (8,),
                                                                              ((c8 * 8 % TILE_KB) // 8,)))
                        r_full.release()
                        cute.arch.fence_proxy("async.shared", space="cta")
                        for st in stages:
                            st.commit()

    # ======================= TMA (13) / MMA (12) =======================
    if warp_idx >= 12:
        set_regs(REGS_OTH)
    if warp_idx == TMA_WARP:
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            for i in cutlass.range(NKT, unroll=1):
                w_empty = w_prod.acquire_and_advance()
                cute.copy(tma_w, gW_[(None, i, 0)], sW_[(None, w_empty.index)],
                          tma_bar_ptr=w_empty.barrier, mcast_mask=mcast_mask,
                          cache_policy=cutlass.Int64(CP_EVICT_LAST))
        w_prod.tail()
    if warp_idx == R_TMA_WARP:
        gRv = cute.local_tile(mRt, (128, 64), (None, None))
        sR_, gR_ = cpasync.tma_partition(tma_r, 0, cute.make_layout(1), cute.group_modes(sRr, 0, 2),
                                         cute.group_modes(gRv, 0, 2))
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            for p in cutlass.range_constexpr(len(PASSES)):
                for grp in GROUPS_P[p]:
                    q = M_INFO[grp[0]][0]
                    for sc in cutlass.range_constexpr(4):
                        r_empty = r_prod.acquire_and_advance()
                        cute.copy(tma_r, gR_[(None, tile, q * 4 + sc)], sR_[(None, r_empty.index)],
                                  tma_bar_ptr=r_empty.barrier)
        r_prod.tail()
    if warp_idx == MMA_WARP:
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            for p in cutlass.range_constexpr(len(PASSES)):
                regs = PASSES[p][2]
                empties = []
                for rg in regs:
                    if cutlass.const_expr(rg == 0):
                        empties.append(acc0_prod.acquire_and_advance())
                    else:
                        empties.append(acc1_prod.acquire_and_advance())
                for kt in cutlass.range_constexpr(len(KT_ORDER[p])):
                    a_full = a_cons.wait_and_advance()
                    for rg in regs:
                        w_full = w_cons.wait_and_advance()
                        for kb in cutlass.range_constexpr(TILE_K // TILE_KB):
                            mma.set(tcgen05.Field.ACCUMULATE, kt > 0 or kb > 0)
                            cute.gemm(mma, tAccB[rg], tCrA[(None, None, kb, a_full.index)],
                                      tCrW[(None, None, kb, w_full.index)], tAccB[rg])
                        w_full.release()
                    a_full.release()
                for e_ in empties:
                    e_.commit()

    # ======================= epilogue (warps 0-3, lane = edge) =======================
    if warp_idx < 4:
        set_regs(REGS_EPI)
        rAcc = cute.make_rmem_tensor(frag_shape, acc_dtype)
        rAccf = cute.make_tensor(rAcc.iterator, cute.make_layout(SUBW))
        o16 = cute.make_rmem_tensor(cute.make_layout(SUBW), io_dtype)
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            for p in cutlass.range_constexpr(len(PASSES)):
                for ri, rg in enumerate(PASSES[p][2]):
                    dst, dcol, nval, sig = PASSES[p][3][ri]
                    boff = PASSES[p][4] + ri * 256
                    if cutlass.const_expr(rg == 0):
                        acc_full = acc0_cons.wait_and_advance()
                    else:
                        acc_full = acc1_cons.wait_and_advance()
                    for j in cutlass.range_constexpr(0 if probe & 16 else nval // SUBW):   # probe 16: no epilogue work
                        col = rg * 256 + j * SUBW
                        cute.copy(ld_copy, tD512[None, None, col // SUBW], rAcc)
                        b = cute.local_tile(mBias, (SUBW,), (boff // SUBW + j,)).load()
                        v = rAccf.load() + b
                        if cutlass.const_expr(sig):
                            v = 1.0 / (1.0 + cute.math.exp(-v, fastmath=True))
                        o16.store(v.to(io_dtype))
                        for hh in cutlass.range_constexpr(SUBW // 8):
                            cg = (dcol + j * SUBW) // 8 + hh
                            if cutlass.const_expr(dst == 0):
                                row = (tile * 32 + cg) * 128 + lane
                                cute.autovec_copy(cute.local_tile(o16, (8,), (hh,)), mG[row, None])
                            else:
                                row = (tile * 144 + cg) * 128 + lane
                                cute.autovec_copy(cute.local_tile(o16, (8,), (hh,)), mZ[row, None])
                    acc_full.release()

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr, 512)


@cute.jit
def k01_host(w: cute.Tensor, r: cute.Tensor, src: cute.Tensor, tgt: cute.Tensor, d: cute.Tensor,
             x: cute.Tensor, bias: cute.Tensor, z: cute.Tensor, g: cute.Tensor, cnt: cute.Tensor,
             num_ctas: cutlass.Int32, stream: cuda.CUstream, probe: cutlass.Constexpr = 0):
    """w = Wflat [76*256, 64] FP16 (K-major B, k-tiles in consumption order), r FP16 [Ep,1536], x FP16 [N,9,128],
    bias fp32 [6*256], z = save_z viewed [Ep/128*144*128, 8], g = save_g viewed [Ep/128*32*128, 8]"""
    K = tcgen05.OperandMajorMode.K
    mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
        io_dtype, acc_dtype, (128, TILE_N, 16), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, K, K))
    w_l = sm100_utils.make_smem_layout_b(mma, (TILE_M, TILE_N, TILE_K), io_dtype, W_STAGES)
    a_l = sm100_utils.make_smem_layout_a(mma, (TILE_M, TILE_N, TILE_K), io_dtype, A_STAGES)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id,))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
    atom, tw = cute.nvgpu.make_tiled_tma_atom_B(op, w, cute.select(w_l, mode=[0, 1, 2]),
                                                (TILE_M, TILE_N, TILE_K), mma, cta_layout_vmnk.shape)
    r_l = cute.make_layout((128, 64), stride=(64, 1))
    a_r, t_r = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), r, r_l, (128, 64))
    k01_kernel(mma, atom, tw, a_r, t_r, r, src, tgt, d, x, bias, z, g, cnt, w_l, a_l, cta_layout_vmnk,
               probe).launch(grid=(num_ctas, 1, 1), block=(NTHREADS, 1, 1), min_blocks_per_mp=1, stream=stream)


# ------------------------------------------------------------------ host side
def arrange_w(W0, b0, W1, W2):
    """Wflat [76*256, 64] FP16 (k-tile i of the tile loop = rows i*256..) and bias [6*256] fp32 per pass"""
    import torch
    dev = W0.device
    W0p = torch.zeros(768, 768, device=dev)
    W0p[:640] = W0.float()
    b = torch.zeros(6 * 256, device=dev)
    b[:640] = b0.float()
    mblk = {0: W0p, 3: W1.float(), 7: W2.float()}
    tiles = []
    for p, pp in enumerate(PASSES):
        Wm = mblk[pp[0]]
        for M, sc in KT_ORDER[p]:
            k0 = (M - pp[0]) * 256 + sc * 64
            for ri in range(len(pp[2])):
                r0 = pp[5] + ri * 256
                tiles.append(Wm[r0:r0 + 256, k0:k0 + 64])
    assert len(tiles) == NKT
    return torch.cat(tiles, 0).half().contiguous(), b.contiguous()


_KERNELS = {}


def k01_cute(wflat, bias, R, src, tgt, d, x16, save_z, save_g, cnt, num_ctas, probe=0):
    """save_z (Ep/128,144,128,8) / save_g (Ep/128,32,128,8) FP16 ilv, on torch's current stream"""
    import torch
    from cutlass.cute.runtime import from_dlpack
    x3 = x16.view(x16.shape[0], 9, 128)
    ts = [wflat, R, src, tgt, d, x3, bias, save_z.view(-1, 8), save_g.view(-1, 8), cnt]
    cu = [from_dlpack(t, assumed_align=16) for t in ts] + [num_ctas]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (probe, W_STAGES, A_STAGES, R_STAGES, REGS_PROD, IB, PLAN, SUBW) + tuple(tuple(t.shape) for t in ts)
    if key not in _KERNELS:
        _KERNELS[key] = cute.compile(k01_host, *cu, stream, probe)
    _KERNELS[key](*cu, stream)
