"""node_geo_cu v2: two edges per loop iteration (all loads of both edges issued before the compute of the
first -> the second edge's DRAM latency overlaps the first edge's ~600 instructions). Same contract."""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

from dynamis_model.nnp.uma_fused.node_geo_cu import BLK, LB, ORDER, PAIRS, PIDX
from dynamis_model.nnp.uma_fused.reference import M_PERM, RAD_ROW


def _loads(w, X, ind):
    w(f"{ind}const float dA{X} = __ldg(d + e{X} * 81 + offA);\n{ind}const float dB{X} = lane < 3 ? __ldg(d + e{X} * 81 + offB) : 0.f;\n")
    w(f"{ind}const long rb{X} = R_L == 1 ? (e{X} >> 7) * (128 * 1536) + (e{X} & 127) * 8 : e{X} * 1536;\n")
    for R in range(9):
        if R < 3:
            base = f"da0 + e{X} * 768 + {R * 256}"
        elif R < 7:
            base = f"da1 + e{X} * 1024 + {(R - 3) * 256}"
        else:
            base = f"da2 + e{X} * 512 + {(R - 7) * 256}"
        w(f"{ind}const float4 a{X}{R} = ld_h4({base} + SIDE * 128 + c);\n")
    for q in range(6):
        w(f"{ind}const int col{X}{q} = {q * 256} + SIDE * 128 + c;\n")
        w(f"{ind}const float4 r{X}{q} = R_L == 1 ? ld_h4(rad + rb{X} + (col{X}{q} >> 3) * 1024 + (col{X}{q} & 7)) : ld_h4(rad + rb{X} + col{X}{q});\n")


def _compute(w, X, ind):
    w(f"{ind}float4 dr;\n")
    for p in range(35):
        w(f"{ind}float p{p};\n")
    for t, R in enumerate(ORDER):
        L, q = M_PERM[R], RAD_ROW[R]
        lo, hi = BLK[LB[L]]
        w(f"{ind}{{ const float4 a = a{X}{R}; const float4 r = r{X}{q};\n")
        for j in range(lo, hi):
            P = PIDX[(L, j)]
            src = f"__shfl_sync(F, dA{X}, {P})" if P < 32 else f"__shfl_sync(F, dB{X}, {P - 32})"
            w(f"{ind}  const float D{j} = {src};\n")
        for comp in "xyzw":
            w(f"{ind}  const float y{comp} = " + " + ".join(f"D{j} * x{j}.{comp}" for j in range(lo, hi)) + ";\n")
        w(f"{ind}  const float4 dy = make_float4(a.x * r.x, a.y * r.y, a.z * r.z, a.w * r.w);\n")
        first_q = t == 0 or RAD_ROW[ORDER[t - 1]] != q
        last_q = t == 8 or RAD_ROW[ORDER[t + 1]] != q
        if first_q:
            w(f"{ind}  dr = make_float4(a.x * yx, a.y * yy, a.z * yz, a.w * yw);\n")
        else:
            w(f"{ind}  dr.x += a.x * yx; dr.y += a.y * yy; dr.z += a.z * yz; dr.w += a.w * yw;\n")
        if last_q:
            w(f"{ind}  *reinterpret_cast<float4*>(drad + eo{X} * 1536 + {q * 256} + SIDE * 128 + c) = dr;\n")
        for j in range(lo, hi):
            P = PIDX[(L, j)]
            w(f"{ind}  p{P} = dy.x * x{j}.x + dy.y * x{j}.y + dy.z * x{j}.z + dy.w * x{j}.w;\n")
            w(f"{ind}  g{j}.x += D{j} * dy.x; g{j}.y += D{j} * dy.y; g{j}.z += D{j} * dy.z; g{j}.w += D{j} * dy.w;\n")
        w(f"{ind}}}\n")
    h = 16
    while h >= 1:
        w(f"{ind}{{ const bool up = (lane & {h}) != 0;\n")
        for i in range(h):
            w(f"{ind}  {{ const float s = up ? p{i} : p{i + h}; const float kk = up ? p{i + h} : p{i}; "
              f"p{i} = kk + __shfl_xor_sync(F, s, {h}); }}\n")
        w(f"{ind}}}\n")
        h //= 2
    for i in (32, 33, 34):
        for hh in (16, 8, 4, 2, 1):
            w(f"{ind}p{i} += __shfl_xor_sync(F, p{i}, {hh});\n")
    w(f"{ind}{{ const float vB = lane == 0 ? p32 : (lane == 1 ? p33 : p34);\n")
    w(f"{ind}  float* o = dD + eo{X} * 81;\n")
    w(f"{ind}  if (FIRST) {{ o[offA] = p0; if (lane < 3) o[offB] = vB; }}\n")
    w(f"{ind}  else {{ o[offA] += p0; if (lane < 3) o[offB] += vB; }} }}\n")


def _gen():
    o = []
    w = o.append
    w("#include <cuda_fp16.h>\n#include <cstdint>\n")
    w("__device__ __forceinline__ float4 ld_h4(const __half* p) {\n"
      "  uint2 u = __ldg(reinterpret_cast<const uint2*>(p));\n"
      "  float2 a = __half22float2(*reinterpret_cast<__half2*>(&u.x)), b = __half22float2(*reinterpret_cast<__half2*>(&u.y));\n"
      "  return make_float4(a.x, a.y, b.x, b.y);\n}\n")
    w("__constant__ int PAIR_OFF[35] = {" + ", ".join(str(L * 9 + j) for L, j in PAIRS) + "};\n")
    w("template <int SIDE, bool FIRST, int R_L>\n__global__ void __launch_bounds__(128) ngk(\n"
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
    w("  const int start = ptr[n], end = ptr[n + 1];\n")
    w("  for (int kb = start; kb < end; kb += 32) {\n")
    w("   const int kl = kb + lane;\n   const int eL = kl < end ? eidx[kl] : 0;\n   const int eoL = kl < end ? orig[eL] : 0;\n")
    w("   const int kn = min(32, end - kb);\n")
    w("   for (int kk = 0; kk < kn; kk += 2) {\n")
    w("    const bool hasB = kk + 1 < kn;\n")
    w("    const long eA = __shfl_sync(F, eL, kk);\n    const long eoA = __shfl_sync(F, eoL, kk);\n")
    w("    const long eB = __shfl_sync(F, eL, hasB ? kk + 1 : kk);\n    const long eoB = __shfl_sync(F, eoL, hasB ? kk + 1 : kk);\n")
    _loads(w, "A", "    ")
    _loads(w, "B", "    ")
    w("    {\n")
    _compute(w, "A", "     ")
    w("    }\n    if (hasB) {\n")
    _compute(w, "B", "     ")
    w("    }\n   }\n  }\n")
    for j in range(9):
        w(f"  {{ float4* q = reinterpret_cast<float4*>(dx + n * 1152 + {j * 128} + c);\n")
        w(f"    if (FIRST) *q = g{j}; else {{ float4 v = *q; v.x += g{j}.x; v.y += g{j}.y; v.z += g{j}.z; v.w += g{j}.w; *q = v; }} }}\n")
    w("}\n\n")
    w('extern "C" void node_geo_launch(const float* x, const float* d, const __half* da0, const __half* da1,\n'
      '    const __half* da2, const __half* rad, const int* orig, const int* ptr0, const int* eidx0,\n'
      '    const int* ptr1, const int* eidx1, float* dx, float* drad, float* dD, int N, int r_layout, void* stream) {\n'
      '  cudaStream_t s = (cudaStream_t)stream; dim3 g((N + 3) / 4), b(128);\n'
      '  if (r_layout == 1) {\n'
      '    ngk<1, true, 1><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD, N);\n'
      '    ngk<0, false, 1><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD, N);\n'
      '  } else {\n'
      '    ngk<1, true, 0><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD, N);\n'
      '    ngk<0, false, 0><<<g, b, 0, s>>>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD, N);\n'
      '  }\n}\n')
    return "".join(o)


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        src = _gen()
        hsh = hashlib.sha1(src.encode()).hexdigest()[:12]
        d = os.path.join(tempfile.gettempdir(), f"uma_node_geo_cu2_{os.getuid()}")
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


def node_geo_cu2(x, d, da, radial, csr, orig, num_out, r_layout):
    lib = _lib()
    dev = x.device
    N = x.shape[0]
    dx = torch.empty(N, 9, 128, device=dev, dtype=torch.float32)
    drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    dD = torch.zeros(num_out, 81, device=dev, dtype=torch.float32)
    ts = [x, d, *da, radial, orig, *csr, dx, drad, dD]
    for t in ts:
        assert t.is_contiguous()
    lib.node_geo_launch(*[ctypes.c_void_p(t.data_ptr()) for t in ts], ctypes.c_int(N), ctypes.c_int(r_layout),
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return dx, dD, drad
