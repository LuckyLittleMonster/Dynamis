"""Round-3 copy of node_geo_cu with L2 evict-first / L1 no-allocate loads for the streamed da / radial (ld_h4)."""
"""Round-2 S3 (node / geometry backward) as GENERATED straight-line CUDA (every (L, j) pair and
every M-row unrolled with named scalar registers -> no local-memory arrays), built with plain
nvcc into a small .so (no torch headers: ~10 s build) and called through ctypes.
One warp per (node, side), lane = 4 channels; see node_geo_cuda.py for the algorithm.
tgt pass (side 1) writes dx / dD, src pass (side 0) adds (fixed order, deterministic).
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

from dynamis_model.nnp.uma_fused.reference import M_PERM, RAD_ROW

LB = [0, 1, 1, 1, 2, 2, 2, 2, 2]
BLK = {0: (0, 1), 1: (1, 4), 2: (4, 9)}
ORDER = (0, 1, 2, 3, 5, 4, 6, 7, 8)      # M-rows; rows sharing a radial row are adjacent


def _pairs():
    ps = []
    for L in range(9):
        lo, hi = BLK[LB[L]]
        ps += [(L, j) for j in range(lo, hi)]
    return ps


PAIRS = _pairs()                          # 35 (L, j), pair index p
PIDX = {lj: p for p, lj in enumerate(PAIRS)}


MINB = int(os.environ.get("NGCU_MINB", "0"))
SIDES = int(os.environ.get("NGCU_SIDES", "3"))
FF2 = int(os.environ.get("NGCU_FF2", "1"))       # Blackwell packed fp32 FMA (__ffma2_rn) for y / dx / dD partials   # timing ablation: 1 = tgt pass only, 2 = src pass only    # __launch_bounds__ min blocks per SM (0 = none)


def _gen():
    o = []
    w = o.append
    w("#include <cuda_fp16.h>\n#include <cstdint>\n")
    w("__device__ __forceinline__ float4 ld_h4(const __half* p) {\n"
      "  uint2 u; asm(\"{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\\n ld.global.nc.L2::cache_hint.v2.b32 {%0, %1}, [%2], pol; }\" : \"=r\"(u.x), \"=r\"(u.y) : \"l\"(p));\n"
      "  float2 a = __half22float2(*reinterpret_cast<__half2*>(&u.x)), b = __half22float2(*reinterpret_cast<__half2*>(&u.y));\n"
      "  return make_float4(a.x, a.y, b.x, b.y);\n}\n")
    w("__constant__ int PAIR_OFF[35] = {" + ", ".join(str(L * 9 + j) for L, j in PAIRS) + "};\n")
    w("template <int SIDE, bool FIRST, int R_L>\n__global__ void __launch_bounds__(128" + (f", {MINB}" if MINB else "") + ") ngk(\n"
      "  const float* __restrict__ x, const float* __restrict__ d, const __half* __restrict__ da0,\n"
      "  const __half* __restrict__ da1, const __half* __restrict__ da2, const __half* __restrict__ rad,\n"
      "  const int* __restrict__ orig, const int* __restrict__ ptr, const int* __restrict__ eidx,\n"
      "  float* __restrict__ dx, float* __restrict__ drad, float* __restrict__ dD, int N) {\n")
    w("  const int lane = threadIdx.x & 31;\n  const long n = (long)blockIdx.x * 4 + (threadIdx.x >> 5);\n"
      "  if (n >= N) return;\n  const int c = lane * 4;\n  const unsigned F = 0xffffffffu;\n")
    w("  const int offA = PAIR_OFF[lane];\n  const int offB = PAIR_OFF[lane < 3 ? 32 + lane : 32];\n")
    for j in range(9):
        w(f"  const float4 x{j} = __ldg(reinterpret_cast<const float4*>(x + n * 1152 + {j * 128} + c));\n")
        w(f"  float4 g{j} = make_float4(0.f, 0.f, 0.f, 0.f);\n")
    # start / end through a lane-0 shuffle: provably warp-uniform -> no collective fix-up code around the shuffles
    w("  const int start = __shfl_sync(F, ptr[n], 0), end = __shfl_sync(F, ptr[n + 1], 0);\n")
    # edge indices / output rows fetched 32 at a time by the lanes, broadcast by shuffles
    w("  for (int kb = start; kb < end; kb += 32) {\n")
    w("   const int kl = kb + lane;\n   const int eL = kl < end ? eidx[kl] : 0;\n   const int eoL = kl < end ? orig[eL] : 0;\n")
    w("   const int kn = min(32, end - kb);\n")
    w("   for (int kk = 0; kk < kn; ++kk) {\n")
    w("    const long e = __shfl_sync(F, eL, kk);\n    const long eo = __shfl_sync(F, eoL, kk);\n")
    w("    const float dA = __ldg(d + e * 81 + offA);\n    const float dB = lane < 3 ? __ldg(d + e * 81 + offB) : 0.f;\n")
    w("    const long rbase = R_L == 1 ? (e >> 7) * (128 * 1536) + (e & 127) * 8 : e * 1536;\n")
    w("    float4 dr;\n")
    for p in range(35):
        w(f"    float p{p};\n")
    for t, R in enumerate(ORDER):
        L, q = M_PERM[R], RAD_ROW[R]
        lo, hi = BLK[LB[L]]
        if R < 3:
            base = f"da0 + e * 768 + {R * 256}"
        elif R < 7:
            base = f"da1 + e * 1024 + {(R - 3) * 256}"
        else:
            base = f"da2 + e * 512 + {(R - 7) * 256}"
        w(f"    {{ // M-row {R}, L {L}, radial row {q}\n")
        w(f"      const float4 a = ld_h4({base} + SIDE * 128 + c);\n")
        w(f"      const int col = {q * 256} + SIDE * 128 + c;\n")
        w("      const float4 r = R_L == 1 ? ld_h4(rad + rbase + (col >> 3) * 1024 + (col & 7)) : ld_h4(rad + rbase + col);\n")
        for j in range(lo, hi):
            P = PIDX[(L, j)]
            src = f"__shfl_sync(F, dA, {P})" if P < 32 else f"__shfl_sync(F, dB, {P - 32})"
            w(f"      const float D{j} = {src};\n")
        if FF2:
            for hf, (c1, c2) in (("a", ("x", "y")), ("b", ("z", "w"))):
                expr = "make_float2(0.f, 0.f)"
                for j in range(lo, hi):
                    expr = f"__ffma2_rn(make_float2(D{j}, D{j}), make_float2(x{j}.{c1}, x{j}.{c2}), {expr})"
                w(f"      const float2 y{hf} = {expr};\n")
            w("      const float yx = ya.x, yy = ya.y, yz = yb.x, yw = yb.y;\n")
        else:
            for comp in "xyzw":
                w(f"      const float y{comp} = " + " + ".join(f"D{j} * x{j}.{comp}" for j in range(lo, hi)) + ";\n")
        w("      const float4 dy = make_float4(a.x * r.x, a.y * r.y, a.z * r.z, a.w * r.w);\n")
        first_q = t == 0 or RAD_ROW[ORDER[t - 1]] != q
        last_q = t == 8 or RAD_ROW[ORDER[t + 1]] != q
        if first_q:
            w("      dr = make_float4(a.x * yx, a.y * yy, a.z * yz, a.w * yw);\n")
        else:
            w("      dr.x += a.x * yx; dr.y += a.y * yy; dr.z += a.z * yz; dr.w += a.w * yw;\n")
        if last_q:
            w(f"      *reinterpret_cast<float4*>(drad + eo * 1536 + {q * 256} + SIDE * 128 + c) = dr;\n")
        for j in range(lo, hi):
            P = PIDX[(L, j)]
            if FF2:
                w(f"      {{ const float2 t = __ffma2_rn(make_float2(dy.z, dy.w), make_float2(x{j}.z, x{j}.w), "
                  f"__fmul2_rn(make_float2(dy.x, dy.y), make_float2(x{j}.x, x{j}.y))); p{P} = t.x + t.y;\n")
                w(f"        const float2 ga = __ffma2_rn(make_float2(D{j}, D{j}), make_float2(dy.x, dy.y), make_float2(g{j}.x, g{j}.y));\n")
                w(f"        const float2 gb = __ffma2_rn(make_float2(D{j}, D{j}), make_float2(dy.z, dy.w), make_float2(g{j}.z, g{j}.w));\n")
                w(f"        g{j} = make_float4(ga.x, ga.y, gb.x, gb.y); }}\n")
            else:
                w(f"      p{P} = dy.x * x{j}.x + dy.y * x{j}.y + dy.z * x{j}.z + dy.w * x{j}.w;\n")
                w(f"      g{j}.x += D{j} * dy.x; g{j}.y += D{j} * dy.y; g{j}.z += D{j} * dy.z; g{j}.w += D{j} * dy.w;\n")
        w("    }\n")
    # reduce-scatter p0..p31: lane ends with sum of pair `lane` in p0
    h = 16
    while h >= 1:
        w(f"    {{ const bool up = (lane & {h}) != 0;\n")
        for i in range(h):
            w(f"      {{ const float s = up ? p{i} : p{i + h}; const float kk = up ? p{i + h} : p{i}; "
              f"p{i} = kk + __shfl_xor_sync(F, s, {h}); }}\n")
        w("    }\n")
        h //= 2
    for i in (32, 33, 34):
        for hh in (16, 8, 4, 2, 1):
            w(f"    p{i} += __shfl_xor_sync(F, p{i}, {hh});\n")
    w("    const float vB = lane == 0 ? p32 : (lane == 1 ? p33 : p34);\n")
    w("    float* o = dD + eo * 81;\n")
    w("    if (FIRST) { o[offA] = p0; if (lane < 3) o[offB] = vB; }\n")
    w("    else { o[offA] += p0; if (lane < 3) o[offB] += vB; }\n")
    w("   }\n  }\n")
    for j in range(9):
        w(f"  {{ float4* q = reinterpret_cast<float4*>(dx + n * 1152 + {j * 128} + c);\n")
        w(f"    if (FIRST) *q = g{j}; else {{ float4 v = *q; v.x += g{j}.x; v.y += g{j}.y; v.z += g{j}.z; v.w += g{j}.w; *q = v; }} }}\n")
    w("}\n\n")
    t1 = "" if SIDES & 1 else "//"
    t0 = "" if SIDES & 2 else "//"
    w('extern "C" void node_geo_launch(const float* x, const float* d, const __half* da0, const __half* da1,\n'
      '    const __half* da2, const __half* rad, const int* orig, const int* ptr0, const int* eidx0,\n'
      '    const int* ptr1, const int* eidx1, float* dx, float* drad, float* dD, int N, int r_layout, void* stream) {\n'
      '  cudaStream_t s = (cudaStream_t)stream; dim3 g((N + 3) / 4), b(128);\n'
      '  if (r_layout == 1) {\n'
      f'    {t1}ngk<1, true, 1><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD, N);\n'
      f'    {t0}ngk<0, false, 1><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD, N);\n'
      '  } else {\n'
      f'    {t1}ngk<1, true, 0><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD, N);\n'
      f'    {t0}ngk<0, false, 0><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD, N);\n'
      '  }\n}\n')
    return "".join(o)


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        src = _gen()
        hsh = hashlib.sha1(src.encode()).hexdigest()[:12]
        d = os.path.join(tempfile.gettempdir(), f"uma_node_geo_cu_{os.getuid()}")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, f"ng_{hsh}.so")
        if not os.path.exists(so):
            cu = os.path.join(d, f"ng_{hsh}.cu")
            with open(cu, "w") as f:
                f.write(src)
            conda = os.environ.get("CONDA_PREFIX", "")
            inc = ["-I" + os.path.join(conda, "targets", "sbsa-linux", "include")] if conda else []
            subprocess.check_call(["nvcc", "-O3", "-std=c++17", "-gencode=arch=compute_100a,code=sm_100a", "-shared",
                                   "-Xcompiler", "-fPIC", "-Xptxas", "-v", *inc, "-o", so + ".tmp", cu],
                                  stdout=subprocess.DEVNULL, stderr=open(cu + ".log", "w"))
            os.replace(so + ".tmp", so)
        lib = ctypes.CDLL(so)
        lib.node_geo_launch.restype = None
        _LIB = lib
    return _LIB


def node_geo_cu(x, d, da, radial, csr, orig, num_out, r_layout):
    """same contract as node_geo2.node_geo2 (da = (da0, da1, da2) row-major FP16)"""
    lib = _lib()
    dev = x.device
    N = x.shape[0]
    dx = torch.empty(N, 9, 128, device=dev, dtype=torch.float32)
    drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    dD = torch.zeros(num_out, 81, device=dev, dtype=torch.float32)
    ts = [x, d, *da, radial, orig, *csr, dx, drad, dD]
    for t in ts:
        assert t.is_contiguous()
    ptrs = [ctypes.c_void_p(t.data_ptr()) for t in ts]
    lib.node_geo_launch(*ptrs, ctypes.c_int(N), ctypes.c_int(r_layout),
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return dx, dD, drad
