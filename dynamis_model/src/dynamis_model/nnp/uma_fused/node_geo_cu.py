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
PF = int(os.environ.get("NGCU_PF", "2"))         # >0: cp.async software pipeline, PF stages of per-warp SMEM (see _gen)
SPLIT_N = int(os.environ.get("NGCU_SPLIT_N", "4000"))   # PF only: N <= SPLIT_N -> every node's edge list split over NGCU_SPLIT_NS warps,
                                                      # dx partials [4, N, 1152] summed in fixed order by ngsum (small partitions)
SPLIT_NS = int(os.environ.get("NGCU_SPLIT_NS", "3"))  # parts per node edge list in split mode
WPB = int(os.environ.get("NGCU_WPB", "4"))       # warps (nodes) per block
DLDS = int(os.environ.get("NGCU_DLDS", "0"))     # PF only: D values read by broadcast LDS from the staged row instead of shuffles
CG = int(os.environ.get("NGCU_CG", "1"))         # PF only: 16 B cp.async.cg pieces (L2 only, no L1 allocation) + __syncwarp
STG = 4352                                        # bytes per stage per warp: da 9x256 | radial 6x256 | d 2x128 | old dD 2x128
FF2 = int(os.environ.get("NGCU_FF2", "1"))       # Blackwell packed fp32 FMA (__ffma2_rn) for y / dx / dD partials   # timing ablation: 1 = tgt pass only, 2 = src pass only    # __launch_bounds__ min blocks per SM (0 = none)


def _gen(rad16=False):
    """rad16 (radial fold, NOTES_RAD.md / fused_block_rad): dradial stored FP16 in PACKED row order [Ep, 1536]
    (row e, not orig[e]) for the folded dh GEMM; otherwise fp32 [num_out, 1536] in original edge order"""
    DR = "__half" if rad16 else "float"
    o = []
    w = o.append
    w("#include <cuda_fp16.h>\n#include <cstdint>\n")
    w("__device__ __forceinline__ float4 ld_h4(const __half* p) {\n"
      "  uint2 u = __ldg(reinterpret_cast<const uint2*>(p));\n"
      "  float2 a = __half22float2(*reinterpret_cast<__half2*>(&u.x)), b = __half22float2(*reinterpret_cast<__half2*>(&u.y));\n"
      "  return make_float4(a.x, a.y, b.x, b.y);\n}\n")
    w("__constant__ int PAIR_OFF[35] = {" + ", ".join(str(L * 9 + j) for L, j in PAIRS) + "};\n")
    if PF:
        w("__device__ __forceinline__ void cp8(unsigned s, const void* g) {\n"
          "  asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8;\" :: \"r\"(s), \"l\"(g) : \"memory\"); }\n"
          "__device__ __forceinline__ void cp16(unsigned s, const void* g) {\n"
          "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(s), \"l\"(g) : \"memory\"); }\n"
          "__device__ __forceinline__ void cp4(unsigned s, const void* g) {\n"
          "  asm volatile(\"cp.async.ca.shared.global [%0], [%1], 4;\" :: \"r\"(s), \"l\"(g) : \"memory\"); }\n"
          "__device__ __forceinline__ float4 lds_h4(const unsigned char* p) {\n"
          "  uint2 u = *reinterpret_cast<const uint2*>(p);\n"
          "  float2 a = __half22float2(*reinterpret_cast<__half2*>(&u.x)), b = __half22float2(*reinterpret_cast<__half2*>(&u.y));\n"
          "  return make_float4(a.x, a.y, b.x, b.y);\n}\n")
    w(f"template <int SIDE, bool FIRST, int R_L>\n__global__ void __launch_bounds__({32 * WPB}" + (f", {MINB}" if MINB else "") + ") ngk(\n"
      "  const float* __restrict__ x, const float* __restrict__ d, const __half* __restrict__ da0,\n"
      "  const __half* __restrict__ da1, const __half* __restrict__ da2, const __half* __restrict__ rad,\n"
      "  const int* __restrict__ orig, const int* __restrict__ ptr, const int* __restrict__ eidx,\n"
      f"  float* __restrict__ dx, {DR}* __restrict__ drad, float* __restrict__ dD, int N, int ns, float* __restrict__ dxp) {{\n")
    w(f"  const int lane = threadIdx.x & 31;\n  const long wg = (long)blockIdx.x * {WPB} + (threadIdx.x >> 5);\n"
      "  const long n = wg / ns;\n  const int hh = (int)(wg - n * ns);\n"
      "  if (n >= N) return;\n  const int c = lane * 4;\n  const unsigned F = 0xffffffffu;\n")
    w("  const int offA = PAIR_OFF[lane];\n  const int offB = PAIR_OFF[lane < 3 ? 32 + lane : 32];\n")
    for j in range(9):
        w(f"  const float4 x{j} = __ldg(reinterpret_cast<const float4*>(x + n * 1152 + {j * 128} + c));\n")
        w(f"  float4 g{j} = make_float4(0.f, 0.f, 0.f, 0.f);\n")
    # start / end through a lane-0 shuffle: provably warp-uniform -> no collective fix-up code around the shuffles
    w("  const int s0_ = __shfl_sync(F, ptr[n], 0), e0_ = __shfl_sync(F, ptr[n + 1], 0);\n"
      "  const int start = s0_ + ((e0_ - s0_) * hh) / ns, end = s0_ + ((e0_ - s0_) * (hh + 1)) / ns;\n")
    if PF:
        # per-warp SMEM ring of PF stages; every lane reads back only the bytes its own cp.async wrote -> no syncs
        rad_q = []
        for R in ORDER:
            if RAD_ROW[R] not in rad_q:
                rad_q.append(RAD_ROW[R])
        w("  extern __shared__ __align__(16) unsigned char smraw[];\n")
        w(f"  unsigned char* const wsm = smraw + (threadIdx.x >> 5) * {PF * STG};\n")
        w("  const unsigned wsa = (unsigned)__cvta_generic_to_shared(wsm);\n")
        w("  int kb = start;\n")
        w("  int eA = start + lane < end ? eidx[start + lane] : 0;\n  int oA = start + lane < end ? orig[eA] : 0;\n")
        w("  int eB = start + 32 + lane < end ? eidx[start + 32 + lane] : 0;\n  int oB = start + 32 + lane < end ? orig[eB] : 0;\n")
        # issue(kp, stage) as a macro-like lambda body
        def issue(kp, stage):
            w(f"   {{ const int rr = {kp} - kb;\n")
            w("     const int sA = __shfl_sync(F, eA, rr & 31), sB = __shfl_sync(F, eB, rr & 31);\n")
            w("     const long e = rr < 32 ? sA : sB;\n")
            w("     const int tA = __shfl_sync(F, oA, rr & 31), tB = __shfl_sync(F, oB, rr & 31);\n     const long eo = rr < 32 ? tA : tB;\n"
              "     (void)eo;\n")
            w(f"     if ({kp} < end) {{\n")
            w(f"      const unsigned sb = wsa + ({stage}) * {STG};\n")
            w("      const long rbase = R_L == 1 ? (e >> 7) * (128 * 1536) + (e & 127) * 8 : e * 1536;\n")
            rows = []      # (smem row index, global row-start expression for this side's 128 channels)
            for t, R in enumerate(ORDER):
                if R < 3:
                    base = f"da0 + e * 768 + {R * 256}"
                elif R < 7:
                    base = f"da1 + e * 1024 + {(R - 3) * 256}"
                else:
                    base = f"da2 + e * 512 + {(R - 7) * 256}"
                rows.append(f"{base} + SIDE * 128")
            for qi, q in enumerate(rad_q):
                rows.append(f"rad + rbase + (R_L == 1 ? {(q * 256) // 8 * 1024} + SIDE * {128 // 8 * 1024} + (lane & 15) * 1016 : {q * 256} + SIDE * 128)")
            if CG:
                # row-major radial only (ilv rows are not contiguous): piece = 16 B = 8 channels, 16 pieces per row
                w("      const int c8 = (lane & 15) * 8;\n")
                for jj in range(8):
                    ra, rb = 2 * jj, 2 * jj + 1
                    if rb < len(rows):
                        w(f"      cp16(sb + {ra * 256} + lane * 16, (lane >> 4) ? {rows[rb]} + c8 : {rows[ra]} + c8);\n")
                    else:
                        w(f"      if (lane < 16) cp16(sb + {ra * 256} + lane * 16, {rows[ra]} + c8);\n")
            else:
                for t in range(9):
                    w(f"      cp8(sb + {t * 256} + lane * 8, {rows[t]} + c);\n")
                for qi, q in enumerate(rad_q):
                    w(f"      {{ const int col = {q * 256} + SIDE * 128 + c;\n"
                      f"        cp8(sb + {2304 + qi * 256} + lane * 8, R_L == 1 ? rad + rbase + (col >> 3) * 1024 + (col & 7) : rad + rbase + col); }}\n")
            w("      cp4(sb + 3840 + lane * 4, d + e * 81 + offA);\n      if (lane < 3) cp4(sb + 3968 + lane * 4, d + e * 81 + offB);\n")
            w("      if (!FIRST) { cp4(sb + 4096 + lane * 4, dD + eo * 81 + offA); if (lane < 3) cp4(sb + 4224 + lane * 4, dD + eo * 81 + offB); }\n")
            w("     }\n     asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n   }\n")
        w("  {\n")
        for s_ in range(PF - 1):
            issue(f"(start + {s_})", str(s_))
        w("  }\n")
        w("  int cs = 0;\n")
        w("  for (int k = start; k < end; ++k) {\n")
        w("   if (k - kb == 32) {\n    kb += 32; eA = eB; oA = oB;\n"
          "    eB = kb + 32 + lane < end ? eidx[kb + 32 + lane] : 0;\n    oB = kb + 32 + lane < end ? orig[eB] : 0;\n   }\n")
        if CG or DLDS:
            w("   __syncwarp();\n")
        issue(f"(k + {PF - 1})", f"(cs == 0 ? {PF - 1} : cs - 1)")
        w(f"   asm volatile(\"cp.async.wait_group {PF - 1};\" ::: \"memory\");\n")
        if CG or DLDS:
            w("   __syncwarp();\n")
        w("   {\n    const long eo = __shfl_sync(F, oA, k - kb);\n")
        if rad16:      # packed row of the consumed edge (the FP16 dradial is stored by packed row e)
            w("    const long e = __shfl_sync(F, eA, k - kb);\n")
        w(f"    const unsigned char* const sp = wsm + cs * {STG};\n    cs = cs == {PF - 1} ? 0 : cs + 1;\n")
        w("    const float dA = *reinterpret_cast<const float*>(sp + 3840 + lane * 4);\n"
          "    const float dB = lane < 3 ? *reinterpret_cast<const float*>(sp + 3968 + lane * 4) : 0.f;\n")
        w("    float4 dr;\n")
    else:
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
        if PF:
            w(f"      const float4 a = lds_h4(sp + {t * 256} + lane * 8);\n")
            w(f"      const float4 r = lds_h4(sp + {2304 + rad_q.index(q) * 256} + lane * 8);\n")
        else:
            w(f"      const float4 a = ld_h4({base} + SIDE * 128 + c);\n")
            w(f"      const int col = {q * 256} + SIDE * 128 + c;\n")
            w("      const float4 r = R_L == 1 ? ld_h4(rad + rbase + (col >> 3) * 1024 + (col & 7)) : ld_h4(rad + rbase + col);\n")
        for j in range(lo, hi):
            P = PIDX[(L, j)]
            src = f"__shfl_sync(F, dA, {P})" if P < 32 else f"__shfl_sync(F, dB, {P - 32})"
            if PF and DLDS:
                src = f"*reinterpret_cast<const float*>(sp + {3840 + 4 * P if P < 32 else 3968 + 4 * (P - 32)})"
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
            if rad16:
                w(f"      {{ __half2 h01 = __floats2half2_rn(dr.x, dr.y), h23 = __floats2half2_rn(dr.z, dr.w); uint2 u; "
                  f"u.x = *reinterpret_cast<unsigned*>(&h01); u.y = *reinterpret_cast<unsigned*>(&h23); "
                  f"*reinterpret_cast<uint2*>(drad + e * 1536 + {q * 256} + SIDE * 128 + c) = u; }}\n")
            else:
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
    if PF:
        w("    else { o[offA] = *reinterpret_cast<const float*>(sp + 4096 + lane * 4) + p0;\n"
          "           if (lane < 3) o[offB] = *reinterpret_cast<const float*>(sp + 4224 + lane * 4) + vB; }\n")
        w("   }\n  }\n  asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n")
    else:
        w("    else { o[offA] += p0; if (lane < 3) o[offB] += vB; }\n")
        w("   }\n  }\n")
    w("  if (ns > 1) {\n    float* pp = dxp + ((long)((FIRST ? 0 : ns) + hh) * N + n) * 1152 + c;\n")
    for j in range(9):
        w(f"    *reinterpret_cast<float4*>(pp + {j * 128}) = g{j};\n")
    w("    return;\n  }\n")
    for j in range(9):
        w(f"  {{ float4* q = reinterpret_cast<float4*>(dx + n * 1152 + {j * 128} + c);\n")
        w(f"    if (FIRST) *q = g{j}; else {{ float4 v = *q; v.x += g{j}.x; v.y += g{j}.y; v.z += g{j}.z; v.w += g{j}.w; *q = v; }} }}\n")
    w("}\n\n")
    w("__global__ void ngsum(const float4* __restrict__ p, float4* __restrict__ dx, long n4, int np) {\n"
      "  const long i = (long)blockIdx.x * 256 + threadIdx.x;\n  if (i >= n4) return;\n"
      "  float4 a = p[i];\n"
      "  for (int k = 1; k < np; ++k) { const float4 b = p[k * n4 + i]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n"
      "  dx[i] = a;\n}\n\n")
    t1 = "" if SIDES & 1 else "//"
    t0 = "" if SIDES & 2 else "//"
    w('extern "C" void node_geo_launch(const float* x, const float* d, const __half* da0, const __half* da1,\n'
      '    const __half* da2, const __half* rad, const int* orig, const int* ptr0, const int* eidx0,\n'
      f'    const int* ptr1, const int* eidx1, float* dx, {DR}* drad, float* dD, int N, int r_layout, int ns, float* dxp, void* stream) {{\n'
      f'  cudaStream_t s = (cudaStream_t)stream; dim3 g((N * ns + {WPB - 1}) / {WPB}), b({32 * WPB});\n'
      f'  const int SM = {WPB * PF * STG};\n'
      '  static bool init = false;\n'
      '  if (!init && SM > 0) { init = true;\n'
      '    cudaFuncSetAttribute(ngk<1, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);\n'
      '    cudaFuncSetAttribute(ngk<0, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);\n'
      '    cudaFuncSetAttribute(ngk<1, true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);\n'
      '    cudaFuncSetAttribute(ngk<0, false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); }\n'
      '  if (r_layout == 1) {\n'
      f'    {t1}ngk<1, true, 1><<<g, b, SM, s>>>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD, N, ns, dxp);\n'
      f'    {t0}ngk<0, false, 1><<<g, b, SM, s>>>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD, N, ns, dxp);\n'
      '  } else {\n'
      f'    {t1}ngk<1, true, 0><<<g, b, SM, s>>>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD, N, ns, dxp);\n'
      f'    {t0}ngk<0, false, 0><<<g, b, SM, s>>>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD, N, ns, dxp);\n'
      '  }\n'
      '  if (ns > 1) { const long n4 = (long)N * 288; ngsum<<<(unsigned)((n4 + 255) / 256), 256, 0, s>>>((const float4*)dxp, (float4*)dx, n4, 2 * ns); }\n}\n')
    return "".join(o)


_LIB = None
_LIB16 = None


def _lib(rad16=False):
    global _LIB, _LIB16
    if rad16 and _LIB16 is not None:
        return _LIB16
    if rad16 or _LIB is None:
        src = _gen(rad16)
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
        if rad16:
            _LIB16 = lib
            return lib
        _LIB = lib
    return _LIB


def node_geo_cu(x, d, da, radial, csr, orig, num_out, r_layout, rad16=False):
    """same contract as node_geo2.node_geo2 (da = (da0, da1, da2) row-major FP16).
    rad16=True (radial fold): drad is FP16 [Ep, 1536] in PACKED row order (rows of padding slots unset)"""
    lib = _lib(rad16)
    dev = x.device
    N = x.shape[0]
    dx = torch.empty(N, 9, 128, device=dev, dtype=torch.float32)
    if rad16:
        drad = torch.empty(d.shape[0], 1536, device=dev, dtype=torch.float16)
    else:
        drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    dD = torch.zeros(num_out, 81, device=dev, dtype=torch.float32)
    ts = [x, d, *da, radial, orig, *csr, dx, drad, dD]
    for t in ts:
        assert t.is_contiguous()
    ptrs = [ctypes.c_void_p(t.data_ptr()) for t in ts]
    ns = SPLIT_NS if (PF and N <= SPLIT_N) else 1
    dxp = torch.empty(2 * ns, N, 1152, device=dev, dtype=torch.float32) if ns > 1 else None
    lib.node_geo_launch(*ptrs, ctypes.c_int(N), ctypes.c_int(r_layout), ctypes.c_int(ns),
                        ctypes.c_void_p(dxp.data_ptr() if dxp is not None else None),
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return dx, dD, drad
