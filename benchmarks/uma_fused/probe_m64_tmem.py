"""Hardware check: two M=64 tcgen05 accumulators sharing TMEM columns (lane offset 0 / 16).

D0 = A0 B^T into TMEM lanes {0-15, 32-47, 64-79, 96-111}, D1 = A1 B^T into lanes +16, same
columns. Read back with the plain 32x32b (lane = thread) atom and compare with torch.

    python benchmarks/uma_fused/probe_m64_tmem.py
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack

F16, F32 = cutlass.Float16, cutlass.Float32
M, N, K = 64, 128, 64


@cute.struct
class Storage:
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def probe_kernel(mma: cute.TiledMma, mma128: cute.TiledMma, mA0: cute.Tensor, mA1: cute.Tensor,
                 mB: cute.Tensor, mOut: cute.Tensor, a_l: cute.ComposedLayout, b_l: cute.ComposedLayout,
                 lane_off: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    st = smem.allocate(Storage)
    sA0 = smem.allocate_tensor(F16, a_l.outer, 128, a_l.inner)
    sA1 = smem.allocate_tensor(F16, a_l.outer, 128, a_l.inner)
    sB = smem.allocate_tensor(F16, b_l.outer, 128, b_l.inner)
    for i in cutlass.range(tidx, M * K, 128):
        m, kk = i // K, i % K
        sA0[((m, kk % 16), 0, kk // 16, 0)] = mA0[m, kk]
        sA1[((m, kk % 16), 0, kk // 16, 0)] = mA1[m, kk]
    for i in cutlass.range(tidx, N * K, 128):
        n, kk = i // K, i % K
        sB[((n, kk % 16), 0, kk // 16, 0)] = mB[n, kk]
    cute.arch.fence_proxy("async.shared", space="cta")
    bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
    bar.arrive_and_wait()

    tmem = utils.TmemAllocator(st.tmem_holding_buf.ptr, barrier_for_retrieve=bar)
    tmem.allocate(128)
    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=g128,
        barrier_storage=st.acc_mbar.data_ptr()).make_participants()
    tmem.wait_for_alloc()
    tptr = tmem.retrieve_ptr(F32)
    l64 = mma.make_fragment_C(mma.partition_shape_C((M, N))).layout
    acc0 = cute.make_tensor(tptr, l64)
    acc1 = cute.make_tensor(tptr + lane_off, l64)
    tA0 = mma.make_fragment_A(sA0)
    tA1 = mma.make_fragment_A(sA1)
    tB = mma.make_fragment_B(sB)
    if warp_idx == 0:
        acc_empty = acc_prod.acquire_and_advance()
        mma.set(tcgen05.Field.ACCUMULATE, False)
        for kb in cutlass.range_constexpr(K // 16):
            cute.gemm(mma, acc0, tA0[(None, None, kb, 0)], tB[(None, None, kb, 0)], acc0)
            mma.set(tcgen05.Field.ACCUMULATE, True)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        for kb in cutlass.range_constexpr(K // 16):
            cute.gemm(mma, acc1, tA1[(None, None, kb, 0)], tB[(None, None, kb, 0)], acc1)
            mma.set(tcgen05.Field.ACCUMULATE, True)
        acc_empty.commit()

    # read back all 128 lanes x 128 cols with the M=128 (lane = thread) view
    l128 = mma128.make_fragment_C(mma128.partition_shape_C((128, N))).layout
    t128 = cute.make_tensor(tptr, l128)
    tiler = ((128, 32),)
    ld = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), F32),
                                cute.zipped_divide(t128, tiler)[None, 0])
    thr = ld.get_slice(tidx)
    tD = thr.partition_S(cute.zipped_divide(t128, tiler))
    r = cute.make_rmem_tensor(thr.partition_D(cute.zipped_divide(t128, tiler))[None, None, 0].shape, F32)
    rf = cute.make_tensor(r.iterator, cute.make_layout(32))
    acc_full = acc_cons.wait_and_advance()
    for sb in cutlass.range_constexpr(N // 32):
        cute.copy(ld, tD[None, None, sb], r)
        cute.autovec_copy(rf, cute.local_tile(mOut[tidx, None], (32,), (sb,)))
    acc_full.release()
    tmem.relinquish_alloc_permit()
    bar.arrive_and_wait()
    tmem.free(tptr)


@cute.jit
def probe_host(a0: cute.Tensor, a1: cute.Tensor, b: cute.Tensor, out: cute.Tensor, lane_off: cutlass.Constexpr):
    Km = tcgen05.OperandMajorMode.K
    mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (M, N, 16), tcgen05.CtaGroup.ONE,
                                                   tcgen05.OperandSource.SMEM, Km, Km))
    mma128 = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (128, N, 16), tcgen05.CtaGroup.ONE,
                                                      tcgen05.OperandSource.SMEM, Km, Km))
    a_l = sm100_utils.make_smem_layout_a(mma, (M, N, K), F16, 1)
    b_l = sm100_utils.make_smem_layout_b(mma, (M, N, K), F16, 1)
    probe_kernel(mma, mma128, a0, a1, b, out, a_l, b_l, lane_off).launch(grid=(1, 1, 1), block=(128, 1, 1))


def main():
    torch.manual_seed(0)
    dev = "cuda"
    a0 = torch.randn(M, K, device=dev).half()
    a1 = torch.randn(M, K, device=dev).half()
    b = torch.randn(N, K, device=dev).half()
    ref0, ref1 = a0.float() @ b.float().T, a1.float() @ b.float().T
    lanes = torch.arange(128)
    q, l32 = lanes // 32, lanes % 32
    for name, off in (("lane offset 16 (bits 16+: 16 << 16)", 16 << 16), ("offset 0 (overlap)", 0)):
        out = torch.zeros(128, N, device=dev)
        args = [from_dlpack(t, assumed_align=16) for t in (a0, a1, b, out)]
        fn = cute.compile(probe_host, *args, off)
        fn(*args)
        torch.cuda.synchronize()
        o = out.cpu()
        lo = l32 < 16
        rows = (l32 % 16) + 16 * q
        e0 = (o[lo] - ref0.cpu()[rows[lo]]).abs().max().item()
        e1 = (o[~lo] - ref1.cpu()[rows[~lo]]).abs().max().item()
        print(f"{name}: D0 max err on lanes l%32<16: {e0:.3e}   D1 max err on lanes l%32>=16: {e1:.3e}")


if __name__ == "__main__":
    main()
