import triton
import triton.language as tl

@triton.jit
def k0(x_ptr, src_ptr, tgt_ptr, d_ptr, r_ptr, a_ptr, BE: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BE + tl.arange(0, BE)
    ch = tl.arange(0, 128)
    ns = tl.load(src_ptr + e)
    nt = tl.load(tgt_ptr + e)
    x0 = tl.load(x_ptr + ns[:, None] * 1152 + 0 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x1 = tl.load(x_ptr + ns[:, None] * 1152 + 1 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x2 = tl.load(x_ptr + ns[:, None] * 1152 + 2 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x3 = tl.load(x_ptr + ns[:, None] * 1152 + 3 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x4 = tl.load(x_ptr + ns[:, None] * 1152 + 4 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x5 = tl.load(x_ptr + ns[:, None] * 1152 + 5 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x6 = tl.load(x_ptr + ns[:, None] * 1152 + 6 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x7 = tl.load(x_ptr + ns[:, None] * 1152 + 7 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x8 = tl.load(x_ptr + ns[:, None] * 1152 + 8 * 128 + ch[None, :]).to(tl.float32)
    y = tl.load(d_ptr + e[:, None] * 81 + 0, eviction_policy="evict_first") * x0
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 0 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 0 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 19, eviction_policy="evict_first") * x1 + tl.load(d_ptr + e[:, None] * 81 + 20, eviction_policy="evict_first") * x2 + tl.load(d_ptr + e[:, None] * 81 + 21, eviction_policy="evict_first") * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 256 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 256 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 58, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 59, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 60, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 61, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 62, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 512 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 512 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 28, eviction_policy="evict_first") * x1 + tl.load(d_ptr + e[:, None] * 81 + 29, eviction_policy="evict_first") * x2 + tl.load(d_ptr + e[:, None] * 81 + 30, eviction_policy="evict_first") * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 768 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 768 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 67, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 68, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 69, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 70, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 71, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1024 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1024 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 10, eviction_policy="evict_first") * x1 + tl.load(d_ptr + e[:, None] * 81 + 11, eviction_policy="evict_first") * x2 + tl.load(d_ptr + e[:, None] * 81 + 12, eviction_policy="evict_first") * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 768 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1280 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 49, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 50, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 51, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 52, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 53, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1024 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1536 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 76, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 77, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 78, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 79, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 80, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1280 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1792 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 40, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 41, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 42, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 43, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 44, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1280 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 2048 + ch[None, :], y.to(tl.float16))
    x0 = tl.load(x_ptr + nt[:, None] * 1152 + 0 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x1 = tl.load(x_ptr + nt[:, None] * 1152 + 1 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x2 = tl.load(x_ptr + nt[:, None] * 1152 + 2 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x3 = tl.load(x_ptr + nt[:, None] * 1152 + 3 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x4 = tl.load(x_ptr + nt[:, None] * 1152 + 4 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x5 = tl.load(x_ptr + nt[:, None] * 1152 + 5 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x6 = tl.load(x_ptr + nt[:, None] * 1152 + 6 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x7 = tl.load(x_ptr + nt[:, None] * 1152 + 7 * 128 + ch[None, :], eviction_policy="evict_last").to(tl.float32)
    x8 = tl.load(x_ptr + nt[:, None] * 1152 + 8 * 128 + ch[None, :]).to(tl.float32)
    y = tl.load(d_ptr + e[:, None] * 81 + 0, eviction_policy="evict_first") * x0
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 128 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 128 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 19, eviction_policy="evict_first") * x1 + tl.load(d_ptr + e[:, None] * 81 + 20, eviction_policy="evict_first") * x2 + tl.load(d_ptr + e[:, None] * 81 + 21, eviction_policy="evict_first") * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 384 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 384 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 58, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 59, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 60, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 61, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 62, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 640 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 640 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 28, eviction_policy="evict_first") * x1 + tl.load(d_ptr + e[:, None] * 81 + 29, eviction_policy="evict_first") * x2 + tl.load(d_ptr + e[:, None] * 81 + 30, eviction_policy="evict_first") * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 896 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 896 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 67, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 68, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 69, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 70, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 71, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1152 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1152 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 10, eviction_policy="evict_first") * x1 + tl.load(d_ptr + e[:, None] * 81 + 11, eviction_policy="evict_first") * x2 + tl.load(d_ptr + e[:, None] * 81 + 12, eviction_policy="evict_first") * x3
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 896 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1408 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 49, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 50, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 51, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 52, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 53, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1152 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1664 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 76, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 77, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 78, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 79, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 80, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1408 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 1920 + ch[None, :], y.to(tl.float16))
    y = tl.load(d_ptr + e[:, None] * 81 + 40, eviction_policy="evict_first") * x4 + tl.load(d_ptr + e[:, None] * 81 + 41, eviction_policy="evict_first") * x5 + tl.load(d_ptr + e[:, None] * 81 + 42, eviction_policy="evict_first") * x6 + tl.load(d_ptr + e[:, None] * 81 + 43, eviction_policy="evict_first") * x7 + tl.load(d_ptr + e[:, None] * 81 + 44, eviction_policy="evict_first") * x8
    if SCALE:
        y = y * tl.load(r_ptr + e[:, None] * 1536 + 1408 + ch[None, :], eviction_policy="evict_first").to(tl.float32)
    tl.store(a_ptr + e[:, None] * 2304 + 2176 + ch[None, :], y.to(tl.float16))
