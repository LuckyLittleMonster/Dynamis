"""Building-block check for the TRANSPOSED fused backward (weights = A operand, M = 128; edges = N = 64),
one CTA, one 64-edge tile, m2 block (V2 / W2), single unit R = M7:

    dz^T [256 x 64] = V2^T . dv^T      A = V2^T (K-major), B = dv [64 e x 256] K-major (thread-written)
    dh^T = dz^T * g^T                  epilogue lane = hidden channel, writes dh MN-major into SMEM
    da7^T [256 x 64] = W2[:, :256]^T . dh^T   A = W2^T rows (K-major), B = dh (MN-major, from SMEM)

    python benchmarks/uma_fused/probe_bwd_transposed.py
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05, OperandMajorMode
from cutlass.cute.runtime import from_dlpack

F16, F32 = cutlass.Float16, cutlass.Float32
NE, KM = 64, 256


@cute.struct
class Storage:
    mbar1: cute.struct.MemRange[cutlass.Int64, 2]
    mbar2: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def probe_kernel(mma1: cute.TiledMma, mma2: cute.TiledMma, mDv: cute.Tensor, mA1: cute.Tensor, mG: cute.Tensor,
                 mA2: cute.Tensor, mDz: cute.Tensor, mDa: cute.Tensor,
                 a_l: cute.ComposedLayout, dv_l: cute.ComposedLayout, dh_l: cute.ComposedLayout,
                 redundant: cutlass.Constexpr = False):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    st = smem.allocate(Storage)
    sA = smem.allocate_tensor(F16, a_l.outer, 128, a_l.inner)
    sDv = smem.allocate_tensor(F16, dv_l.outer, 128, dv_l.inner)
    sDh = smem.allocate_tensor(F16, dh_l.outer, 128, dh_l.inner)
    bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
    # operands of GEMM 1 (scalar stores: probe only)
    for i in cutlass.range(tidx, 2 * 128 * KM, 128):
        m, k = i // KM, i % KM
        sA[((m % 128, k % 16), 0, k // 16, m // 128)] = mA1[m, k]
    for i in cutlass.range(tidx, NE * KM, 128):
        n, k = i // KM, i % KM
        sDv[((n, k % 16), 0, k // 16, 0)] = mDv[n, k]
    cute.arch.fence_proxy("async.shared", space="cta")
    bar.arrive_and_wait()

    tmem = utils.TmemAllocator(st.tmem_holding_buf.ptr, barrier_for_retrieve=bar)
    tmem.allocate(256)
    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    p1, c1 = pipeline.PipelineUmmaAsync.create(num_stages=1, producer_group=one, consumer_group=g128,
                                               barrier_storage=st.mbar1.data_ptr()).make_participants()
    p2, c2 = pipeline.PipelineUmmaAsync.create(num_stages=1, producer_group=one, consumer_group=g128,
                                               barrier_storage=st.mbar2.data_ptr()).make_participants()
    tmem.wait_for_alloc()
    tptr = tmem.retrieve_ptr(F32)
    lC = mma1.make_fragment_C(mma1.partition_shape_C((128, NE))).layout
    accs = [cute.make_tensor(tptr + 64 * s, lC) for s in range(4)]   # dz^T tiles 0,1 ; da^T tiles 2,3
    tA1 = mma1.make_fragment_A(sA)
    tB1 = mma1.make_fragment_B(sDv)
    tA2 = mma2.make_fragment_A(sA)
    tB2 = mma2.make_fragment_B(sDh)
    if warp_idx == 0:
        e1 = p1.acquire_and_advance()
        for s in cutlass.range_constexpr(2):
            mma1.set(tcgen05.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(KM // 16):
                if cutlass.const_expr(redundant and s == 1):
                    # rows [-Q | P] of M-tile 1 = M-tile 0's [P | Q] with K halves swapped, first negated
                    half = KM // 32
                    kb_a = kb + half if kb < half else kb - half
                    mma1.set(tcgen05.Field.NEGATE_A, kb < half)
                    cute.gemm(mma1, accs[s], tA1[(None, None, kb_a, 0)], tB1[(None, None, kb, 0)], accs[s])
                else:
                    cute.gemm(mma1, accs[s], tA1[(None, None, kb, s)], tB1[(None, None, kb, 0)], accs[s])
                mma1.set(tcgen05.Field.ACCUMULATE, True)
            mma1.set(tcgen05.Field.NEGATE_A, False)
        e1.commit()

    tiler = ((128, 32),)
    ld = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), F32),
                                cute.zipped_divide(accs[0], tiler)[None, 0])
    thr = ld.get_slice(tidx)
    r = cute.make_rmem_tensor(thr.partition_D(cute.zipped_divide(accs[0], tiler))[None, None, 0].shape, F32)
    rf = cute.make_tensor(r.iterator, cute.make_layout(32))
    f1 = c1.wait_and_advance()
    for s in cutlass.range_constexpr(2):
        tD = thr.partition_S(cute.zipped_divide(accs[s], tiler))
        h = 128 * s + tidx
        for sb in cutlass.range_constexpr(NE // 32):
            cute.copy(ld, tD[None, None, sb], r)
            for j in cutlass.range_constexpr(32):
                e = 32 * sb + j
                dz = rf[j]
                mDz[h, e] = dz
                sDh[((e, h % 16), 0, h // 16, 0)] = (dz * mG[e, h].to(F32)).to(F16)
    f1.release()
    # GEMM 1 is complete (acc wait) -> reuse sA for GEMM 2's A
    for i in cutlass.range(tidx, 2 * 128 * KM, 128):
        m, k = i // KM, i % KM
        sA[((m % 128, k % 16), 0, k // 16, m // 128)] = mA2[m, k]
    cute.arch.fence_proxy("async.shared", space="cta")
    bar.arrive_and_wait()
    if warp_idx == 0:
        e2 = p2.acquire_and_advance()
        for s in cutlass.range_constexpr(2):
            mma2.set(tcgen05.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(KM // 16):
                cute.gemm(mma2, accs[2 + s], tA2[(None, None, kb, s)], tB2[(None, None, kb, 0)], accs[2 + s])
                mma2.set(tcgen05.Field.ACCUMULATE, True)
        e2.commit()
    f2 = c2.wait_and_advance()
    for s in cutlass.range_constexpr(2):
        tD = thr.partition_S(cute.zipped_divide(accs[2 + s], tiler))
        for sb in cutlass.range_constexpr(NE // 32):
            cute.copy(ld, tD[None, None, sb], r)
            cute.autovec_copy(rf, cute.local_tile(mDa[128 * s + tidx, None], (32,), (sb,)))
    f2.release()
    tmem.relinquish_alloc_permit()
    bar.arrive_and_wait()
    tmem.free(tptr, 256)


@cute.jit
def probe_host(dv: cute.Tensor, a1: cute.Tensor, g: cute.Tensor, a2: cute.Tensor, dz: cute.Tensor, da: cute.Tensor,
               redundant: cutlass.Constexpr = False):
    Km, MN = OperandMajorMode.K, OperandMajorMode.MN
    mma1 = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (128, NE, 16), tcgen05.CtaGroup.ONE,
                                                    tcgen05.OperandSource.SMEM, Km, Km))
    mma2 = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (128, NE, 16), tcgen05.CtaGroup.ONE,
                                                    tcgen05.OperandSource.SMEM, Km, MN))
    a_l = sm100_utils.make_smem_layout_a(mma1, (128, NE, KM), F16, 2)
    dv_l = sm100_utils.make_smem_layout_b(mma1, (128, NE, KM), F16, 1)
    dh_l = sm100_utils.make_smem_layout_b(mma2, (128, NE, KM), F16, 1)
    probe_kernel(mma1, mma2, dv, a1, g, a2, dz, da, a_l, dv_l, dh_l, redundant).launch(grid=(1, 1, 1), block=(128, 1, 1))


def main():
    torch.manual_seed(0)
    dev = "cuda"
    dv = torch.randn(NE, KM, device=dev).half()
    V2 = (torch.randn(KM, KM, device=dev) / 16).half()
    h = KM // 2
    P, Q = V2[:h, :h].clone(), V2[:h, h:].clone()       # SO(2) structure [[P, Q], [-Q, P]] (any orientation)
    V2[h:, :h], V2[h:, h:] = -Q, P
    W2 = (torch.randn(KM, 2 * KM, device=dev) / 16).half()
    g = torch.rand(NE, KM, device=dev).half()
    a1 = V2.T.contiguous()                      # A1[m, k] = V2[k, m]
    a2 = W2[:, :KM].T.contiguous()              # A2[m, k] = W2[k, m]
    dz = torch.zeros(KM, NE, device=dev)
    da = torch.zeros(KM, NE, device=dev)
    args = [from_dlpack(t, assumed_align=16) for t in (dv, a1, g, a2, dz, da)]
    for red in (False, True):
        fn = cute.compile(probe_host, *args, red)
        fn(*args)
        torch.cuda.synchronize()
        check(dv, V2, W2, g, dz, da, red)


def check(dv, V2, W2, g, dz, da, red):
    rdz = dv.float() @ V2.float()
    rdh = (rdz * g.float()).half().float()
    rda = rdh @ W2[:, :KM].float()
    rel = lambda p, q: ((p - q).norm() / q.norm()).item()  # noqa: E731
    print(f"redundant={red}: dz^T rel err {rel(dz, rdz.T):.2e}   da7^T rel err {rel(da, rda.T):.2e}")


if __name__ == "__main__":
    main()
