"""K0 of the B4 forward (Triton): conv1 A operands, rotated + radial-scaled, FP16 [Ep, 2304] in M-row order:

    A[e, M, 0:128 | 128:256] = (D[e] x[src | tgt])[L(M)] * radial[e, RAD_ROW[M]]   (src half | tgt half)

Generated straight-line code (copied verbatim from benchmarks/uma_fused/_k0_gen.py, which
benchmarks/uma_fused/probe_k0_rotate.py writes). Inputs: x FP16 [N, 1152], packed src / tgt int32 [Ep],
packed D fp32 [Ep, 81], packed radial FP16 ROW-MAJOR [Ep, 1536]. Launch: grid (Ep // BE,), BE=2,
num_warps=2 (round-2 tuning, 1.05 ms at 16k).
"""
import triton
import triton.language as tl

@triton.jit
def k0(x_ptr, src_ptr, tgt_ptr, d_ptr, r_ptr, a_ptr, BE: tl.constexpr, SCALE: tl.constexpr, cnt_ptr=None,
       DYN: tl.constexpr = False):
    pid = tl.program_id(0)
    if DYN:   # capacity buffers: tiles >= cnt[0] are padding (nothing to compute)
        if pid * BE >= tl.load(cnt_ptr) * 128:
            return
    e = pid * BE + tl.arange(0, BE)
    ch = tl.arange(0, 128)
    ns = tl.load(src_ptr + e)
    nt = tl.load(tgt_ptr + e)
    x0 = tl.load(x_ptr + ns[:, None] * 1152 + 0 * 128 + ch[None, :]).to(tl.float32)
    x1 = tl.load(x_ptr + ns[:, None] * 1152 + 1 * 128 + ch[None, :]).to(tl.float32)
    x2 = tl.load(x_ptr + ns[:, None] * 1152 + 2 * 128 + ch[None, :]).to(tl.float32)
    x3 = tl.load(x_ptr + ns[:, None] * 1152 + 3 * 128 + ch[None, :]).to(tl.float32)
    x4 = tl.load(x_ptr + ns[:, None] * 1152 + 4 * 128 + ch[None, :]).to(tl.float32)
    x5 = tl.load(x_ptr + ns[:, None] * 1152 + 5 * 128 + ch[None, :]).to(tl.float32)
    x6 = tl.load(x_ptr + ns[:, None] * 1152 + 6 * 128 + ch[None, :]).to(tl.float32)
    x7 = tl.load(x_ptr + ns[:, None] * 1152 + 7 * 128 + ch[None, :]).to(tl.float32)
    x8 = tl.load(x_ptr + ns[:, None] * 1152 + 8 * 128 + ch[None, :]).to(tl.float32)
    y = tl.load(d_ptr + e[:, None] * 81 + 0) * x0
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 0 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 0 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 19) * x1 + tl.load(d_ptr + e[:, None] * 81 + 20) * x2 + tl.load(d_ptr + e[:, None] * 81 + 21) * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 256 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 256 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 58) * x4 + tl.load(d_ptr + e[:, None] * 81 + 59) * x5 + tl.load(d_ptr + e[:, None] * 81 + 60) * x6 + tl.load(d_ptr + e[:, None] * 81 + 61) * x7 + tl.load(d_ptr + e[:, None] * 81 + 62) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 512 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 512 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 28) * x1 + tl.load(d_ptr + e[:, None] * 81 + 29) * x2 + tl.load(d_ptr + e[:, None] * 81 + 30) * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 768 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 768 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 67) * x4 + tl.load(d_ptr + e[:, None] * 81 + 68) * x5 + tl.load(d_ptr + e[:, None] * 81 + 69) * x6 + tl.load(d_ptr + e[:, None] * 81 + 70) * x7 + tl.load(d_ptr + e[:, None] * 81 + 71) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1024 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1024 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 10) * x1 + tl.load(d_ptr + e[:, None] * 81 + 11) * x2 + tl.load(d_ptr + e[:, None] * 81 + 12) * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 768 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1280 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 49) * x4 + tl.load(d_ptr + e[:, None] * 81 + 50) * x5 + tl.load(d_ptr + e[:, None] * 81 + 51) * x6 + tl.load(d_ptr + e[:, None] * 81 + 52) * x7 + tl.load(d_ptr + e[:, None] * 81 + 53) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1024 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1536 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 76) * x4 + tl.load(d_ptr + e[:, None] * 81 + 77) * x5 + tl.load(d_ptr + e[:, None] * 81 + 78) * x6 + tl.load(d_ptr + e[:, None] * 81 + 79) * x7 + tl.load(d_ptr + e[:, None] * 81 + 80) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1280 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1792 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 40) * x4 + tl.load(d_ptr + e[:, None] * 81 + 41) * x5 + tl.load(d_ptr + e[:, None] * 81 + 42) * x6 + tl.load(d_ptr + e[:, None] * 81 + 43) * x7 + tl.load(d_ptr + e[:, None] * 81 + 44) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1280 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 2048 + ch[None, :], y.to(tl.float16))
    x0 = tl.load(x_ptr + nt[:, None] * 1152 + 0 * 128 + ch[None, :]).to(tl.float32)
    x1 = tl.load(x_ptr + nt[:, None] * 1152 + 1 * 128 + ch[None, :]).to(tl.float32)
    x2 = tl.load(x_ptr + nt[:, None] * 1152 + 2 * 128 + ch[None, :]).to(tl.float32)
    x3 = tl.load(x_ptr + nt[:, None] * 1152 + 3 * 128 + ch[None, :]).to(tl.float32)
    x4 = tl.load(x_ptr + nt[:, None] * 1152 + 4 * 128 + ch[None, :]).to(tl.float32)
    x5 = tl.load(x_ptr + nt[:, None] * 1152 + 5 * 128 + ch[None, :]).to(tl.float32)
    x6 = tl.load(x_ptr + nt[:, None] * 1152 + 6 * 128 + ch[None, :]).to(tl.float32)
    x7 = tl.load(x_ptr + nt[:, None] * 1152 + 7 * 128 + ch[None, :]).to(tl.float32)
    x8 = tl.load(x_ptr + nt[:, None] * 1152 + 8 * 128 + ch[None, :]).to(tl.float32)
    y = tl.load(d_ptr + e[:, None] * 81 + 0) * x0
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 128 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 128 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 19) * x1 + tl.load(d_ptr + e[:, None] * 81 + 20) * x2 + tl.load(d_ptr + e[:, None] * 81 + 21) * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 384 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 384 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 58) * x4 + tl.load(d_ptr + e[:, None] * 81 + 59) * x5 + tl.load(d_ptr + e[:, None] * 81 + 60) * x6 + tl.load(d_ptr + e[:, None] * 81 + 61) * x7 + tl.load(d_ptr + e[:, None] * 81 + 62) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 640 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 640 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 28) * x1 + tl.load(d_ptr + e[:, None] * 81 + 29) * x2 + tl.load(d_ptr + e[:, None] * 81 + 30) * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 896 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 896 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 67) * x4 + tl.load(d_ptr + e[:, None] * 81 + 68) * x5 + tl.load(d_ptr + e[:, None] * 81 + 69) * x6 + tl.load(d_ptr + e[:, None] * 81 + 70) * x7 + tl.load(d_ptr + e[:, None] * 81 + 71) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1152 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1152 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 10) * x1 + tl.load(d_ptr + e[:, None] * 81 + 11) * x2 + tl.load(d_ptr + e[:, None] * 81 + 12) * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 896 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1408 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 49) * x4 + tl.load(d_ptr + e[:, None] * 81 + 50) * x5 + tl.load(d_ptr + e[:, None] * 81 + 51) * x6 + tl.load(d_ptr + e[:, None] * 81 + 52) * x7 + tl.load(d_ptr + e[:, None] * 81 + 53) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1152 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1664 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 76) * x4 + tl.load(d_ptr + e[:, None] * 81 + 77) * x5 + tl.load(d_ptr + e[:, None] * 81 + 78) * x6 + tl.load(d_ptr + e[:, None] * 81 + 79) * x7 + tl.load(d_ptr + e[:, None] * 81 + 80) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1408 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1920 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 40) * x4 + tl.load(d_ptr + e[:, None] * 81 + 41) * x5 + tl.load(d_ptr + e[:, None] * 81 + 42) * x6 + tl.load(d_ptr + e[:, None] * 81 + 43) * x7 + tl.load(d_ptr + e[:, None] * 81 + 44) * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1408 + ch[None, :]).to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 2176 + ch[None, :], y.to(tl.float16))
