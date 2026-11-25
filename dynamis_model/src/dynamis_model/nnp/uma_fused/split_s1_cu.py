"""Round-2 S1 as GENERATED straight-line CUDA (CUDA cores, no padding waste): per edge only its own
target node's 35 pairs are used (the tensor-core form computes all <= 7 slots = 7x the work).

One warp per edge at a time (8 warps per block = one 128-edge tile, 16 edges per warp), lane = 4 hidden
channels h. Per edge:
    C_p  = Dinv[e, i_p, L(R_p)]  (35 values: one per lane + shuffles)
    for every z-row R (m-blocks m1, m2, m0):  z = act(zp) * g (saved zp / g)
        for every pair p of R's m-block:  w = Wt[tgt, p, R-row slice]  (L1-resident: <= 7 nodes per tile)
            dz += C_p * w ;  P_p += <z, w> (lane partial)
        dzp = dz * act'(zp) -> dh ;  dsg[gate(R)] += dz * zp
    dgate = dsg * g (1 - g) -> dh ;  dDinv[pair p] = warp-sum(P_p) (+ ct for m0) -> lane p writes it
Wt / ct from split_s1.s0_wt. Outputs as split_s1.s1_dz_dinv (dh [Ep, 1408] FP16, dDinv [E, 81]).
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

from dynamis_model.nnp.uma_fused.reference import GATE_IDX, M_PERM
from dynamis_model.nnp.uma_fused.split_s1 import BASE, BLK, K_M, LB, M_ROWS, PAIRS, SEG_CUM, s0_wt, s0_wt_seg, s0_wt_lb, s0_wt_lb32, LB_START, LB_SUMK, ROFF

GPAIRS = [(m, pl, i, R) for m in range(3) for pl, (i, R) in enumerate(PAIRS[m])]     # 35, global pair order
GOFF = [i * 9 + M_PERM[R] for (_, _, i, R) in GPAIRS]


SEG = int(os.environ.get("S1_SEG", "2"))    # 2: l-block Wt (s0_wt_lb), 1: segment-major (s0_wt_seg), 0: per-node records
S1_MINB = int(os.environ.get("S1_MINB", "0"))
S1_FF2 = int(os.environ.get("S1_FF2", "0"))     # packed fp32 FMA for dz (and the dDinv partial products)
SEG_OF_R = {R: k for k, R in enumerate(R for rows in M_ROWS for R in rows)}


def _gen():
    o = []
    w = o.append
    w("#include <cuda_fp16.h>\n#include <cstdint>\n")
    w("__device__ __forceinline__ float4 ld_h4(const __half* p) {\n"
      "  uint2 u = __ldg(reinterpret_cast<const uint2*>(p));\n"
      "  float2 a = __half22float2(*reinterpret_cast<__half2*>(&u.x)), b = __half22float2(*reinterpret_cast<__half2*>(&u.y));\n"
      "  return make_float4(a.x, a.y, b.x, b.y);\n}\n")
    w("__device__ __forceinline__ void st_h4(__half* p, float4 v) {\n"
      "  __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);\n"
      "  uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);\n"
      "  *reinterpret_cast<uint2*>(p) = u;\n}\n")
    w("__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }\n")
    w("typedef " + ("float" if SEG == 3 else "__half") + " WT_T;\n")
    w("__device__ __forceinline__ float4 ld_w4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }\n")
    w("__device__ __forceinline__ float4 ld_w4(const __half* p) { return ld_h4(p); }\n")
    w("__constant__ int GOFF[35] = {" + ", ".join(map(str, GOFF)) + "};\n")
    w("__global__ void __launch_bounds__(256" + (f", {S1_MINB}" if S1_MINB else "") + ") s1k(const __half* __restrict__ sz, const __half* __restrict__ sg,\n"
      "  const float* __restrict__ dinv, const int* __restrict__ tgt, const int* __restrict__ orig,\n"
      "  const WT_T* __restrict__ wt, const float* __restrict__ ct, __half* __restrict__ dh,\n"
      "  float* __restrict__ ddinv, int Ep, int N, const int* __restrict__ cnt) {\n")
    w("  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;\n  const int c = lane * 4;\n"
      "  const unsigned F = 0xffffffffu;\n")
    w("  const int offA = GOFF[lane];\n  const int offB = GOFF[lane < 3 ? 32 + lane : 32];\n")
    # the warp's 16 edges: tgt / orig fetched once by lanes 0..15, broadcast by shuffles
    w("  const long eb = (long)blockIdx.x * 128 + warp * 16;\n  if (eb >= Ep) return;\n"
      "  if (cnt != nullptr && eb >= (long)cnt[0] * 128) return;   // capacity padding tiles\n")
    w("  const int tL = tgt[eb + (lane & 15)];\n  const int oL = orig[eb + (lane & 15)];\n")
    w("  for (int i = 0; i < 16; ++i) {\n")
    w("    const long e = eb + i;\n")
    w("    const long n = __shfl_sync(F, tL, i);\n    const int eo = __shfl_sync(F, oL, i);\n")
    w("    const float cA = __ldg(dinv + e * 81 + offA);\n    const float cB = lane < 3 ? __ldg(dinv + e * 81 + offB) : 0.f;\n")
    for p in range(35):
        src = f"__shfl_sync(F, cA, {p})" if p < 32 else f"__shfl_sync(F, cB, {p - 32})"
        w(f"    const float C{p} = {src};\n    float P{p} = 0.f;\n")
    w("    const WT_T* wn = wt + n * 14208;\n")
    w("    const long zb = (e >> 7) * (128 * 1152) + (e & 127) * 8;\n")
    w("    const long gb = (e >> 7) * (128 * 256) + (e & 127) * 8;\n")
    w("    const float4 g0 = ld_h4(sg + gb + (c >> 3) * 1024 + (c & 7));\n")
    w("    const float4 g1 = ld_h4(sg + gb + ((128 + c) >> 3) * 1024 + (c & 7));\n")
    w("    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = s0;\n")
    for m in (1, 2, 0):
        for rr, R in enumerate(M_ROWS[m]):
            w(f"    {{ // z-row {R} (m{m})\n")
            w(f"      const float4 zp = ld_h4(sz + zb + (({R * 128} + c) >> 3) * 1024 + (c & 7));\n")
            if R == 0:
                w("      const float4 sgm = make_float4(sigm(zp.x), sigm(zp.y), sigm(zp.z), sigm(zp.w));\n")
                w("      const float4 z = make_float4(zp.x * sgm.x, zp.y * sgm.y, zp.z * sgm.z, zp.w * sgm.w);\n")
            else:
                gi = GATE_IDX[R - 1]
                w(f"      const float4 g = g{gi};\n")
                w("      const float4 z = make_float4(zp.x * g.x, zp.y * g.y, zp.z * g.z, zp.w * g.w);\n")
            if S1_FF2:
                w("      float2 dza = make_float2(0.f, 0.f), dzb = dza;\n")
            else:
                w("      float4 dz = make_float4(0.f, 0.f, 0.f, 0.f);\n")
            for gp, (mm, pl, i, Rp) in enumerate(GPAIRS):
                if mm != m:
                    continue
                if SEG >= 2:
                    lb = LB[M_PERM[Rp]]
                    lo, hi = BLK[lb]
                    adr = (f"wt + (long)N * {LB_START[lb]} + n * {(hi - lo) * LB_SUMK[lb]} + "
                           f"{(i - lo) * LB_SUMK[lb] + ROFF[Rp] + rr * 128} + c")
                elif SEG:
                    lo, hi = BLK[LB[M_PERM[Rp]]]
                    k = SEG_OF_R[Rp]
                    adr = (f"wt + (long)N * {SEG_CUM[k]} + n * {(hi - lo) * K_M[m]} + {(i - lo) * K_M[m] + rr * 128} + c")
                else:
                    adr = f"wn + {BASE[m] + pl * K_M[m] + rr * 128} + c"
                w(f"      {{ const float4 v = ld_w4({adr});\n")
                if S1_FF2:
                    w(f"        dza = __ffma2_rn(make_float2(C{gp}, C{gp}), make_float2(v.x, v.y), dza);\n")
                    w(f"        dzb = __ffma2_rn(make_float2(C{gp}, C{gp}), make_float2(v.z, v.w), dzb);\n")
                    w(f"        const float2 t = __ffma2_rn(make_float2(z.z, z.w), make_float2(v.z, v.w), "
                      f"__fmul2_rn(make_float2(z.x, z.y), make_float2(v.x, v.y))); P{gp} += t.x + t.y; }}\n")
                else:
                    w(f"        dz.x += C{gp} * v.x; dz.y += C{gp} * v.y; dz.z += C{gp} * v.z; dz.w += C{gp} * v.w;\n")
                    w(f"        P{gp} += z.x * v.x + z.y * v.y + z.z * v.z + z.w * v.w; }}\n")
            if S1_FF2:
                w("      const float4 dz = make_float4(dza.x, dza.y, dzb.x, dzb.y);\n")
            if R == 0:
                w("      const float4 dzp = make_float4(dz.x * sgm.x * (1.f + zp.x * (1.f - sgm.x)), dz.y * sgm.y * (1.f + zp.y * (1.f - sgm.y)),\n"
                  "                                    dz.z * sgm.z * (1.f + zp.z * (1.f - sgm.z)), dz.w * sgm.w * (1.f + zp.w * (1.f - sgm.w)));\n")
            else:
                gi = GATE_IDX[R - 1]
                w("      const float4 dzp = make_float4(dz.x * g.x, dz.y * g.y, dz.z * g.z, dz.w * g.w);\n")
                w(f"      s{gi}.x += dz.x * zp.x; s{gi}.y += dz.y * zp.y; s{gi}.z += dz.z * zp.z; s{gi}.w += dz.w * zp.w;\n")
            w(f"      st_h4(dh + e * 1408 + {256 + R * 128} + c, dzp);\n")
            w("    }\n")
    w("    st_h4(dh + e * 1408 + c, make_float4(s0.x * g0.x * (1.f - g0.x), s0.y * g0.y * (1.f - g0.y), s0.z * g0.z * (1.f - g0.z), s0.w * g0.w * (1.f - g0.w)));\n")
    w("    st_h4(dh + e * 1408 + 128 + c, make_float4(s1.x * g1.x * (1.f - g1.x), s1.y * g1.y * (1.f - g1.y), s1.z * g1.z * (1.f - g1.z), s1.w * g1.w * (1.f - g1.w)));\n")
    h = 16
    while h >= 1:
        w(f"    {{ const bool up = (lane & {h}) != 0;\n")
        for i in range(h):
            w(f"      {{ const float s = up ? P{i} : P{i + h}; const float kk = up ? P{i + h} : P{i}; "
              f"P{i} = kk + __shfl_xor_sync(F, s, {h}); }}\n")
        w("    }\n")
        h //= 2
    for i in (32, 33, 34):
        for hh in (16, 8, 4, 2, 1):
            w(f"    P{i} += __shfl_xor_sync(F, P{i}, {hh});\n")
    w("    if (eo >= 0) {\n")
    w("      float vA = P0;\n      if (lane < 9) vA += __ldg(ct + n * 16 + lane);   // m0 pairs = global pairs 0..8\n")
    w("      ddinv[(long)eo * 81 + offA] = vA;\n")
    w("      if (lane < 3) ddinv[(long)eo * 81 + offB] = lane == 0 ? P32 : (lane == 1 ? P33 : P34);\n    }\n")
    w("  }\n}\n\n")
    w('extern "C" void s1_launch(const __half* sz, const __half* sg, const float* dinv, const int* tgt, const int* orig,\n'
      '    const void* wt, const float* ct, __half* dh, float* ddinv, int Ep, int N, const int* cnt, void* stream) {\n'
      '  s1k<<<(Ep + 127) / 128, 256, 0, (cudaStream_t)stream>>>(sz, sg, dinv, tgt, orig, (const WT_T*)wt, ct, dh, ddinv, Ep, N, cnt);\n}\n')
    return "".join(o)


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        src = _gen()
        hsh = hashlib.sha1(src.encode()).hexdigest()[:12]
        d = os.path.join(tempfile.gettempdir(), f"uma_split_s1_cu_{os.getuid()}")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, f"s1_{hsh}.so")
        if not os.path.exists(so):
            cu = os.path.join(d, f"s1_{hsh}.cu")
            with open(cu, "w") as f:
                f.write(src)
            conda = os.environ.get("CONDA_PREFIX", "")
            inc = ["-I" + os.path.join(conda, "targets", "sbsa-linux", "include")] if conda else []
            subprocess.check_call(["nvcc", "-O3", "-std=c++17", "-gencode=arch=compute_100a,code=sm_100a", "-shared",
                                   "-Xcompiler", "-fPIC", "-Xptxas", "-v", *inc, "-o", so + ".tmp", cu],
                                  stdout=subprocess.DEVNULL, stderr=open(cu + ".log", "w"))
            os.replace(so + ".tmp", so)
        lib = ctypes.CDLL(so)
        lib.s1_launch.restype = None
        _LIB = lib
    return _LIB


S1_IMPL = os.environ.get("S1_IMPL", "mma")     # "mma": dispatch to split_s1_mma.s1_mma (same signature / outputs)


def s1_cu(s1w, sz, sg, dinv, tgt, dOut, orig, E, cnt=None):
    """-> dh [Ep, 1408] FP16 row-major, dDinv [E, 81] fp32 (orig order, off-block zero)"""
    if S1_IMPL == "mma":
        from dynamis_model.nnp.uma_fused.split_s1_mma import s1_mma
        return s1_mma(s1w, sz, sg, dinv, tgt, dOut, orig, E, cnt)
    lib = _lib()
    dev = dOut.device
    Ep = tgt.numel()
    Wt, ct = (s0_wt_lb32 if SEG == 3 else s0_wt_lb if SEG == 2 else (s0_wt_seg if SEG else s0_wt))(s1w, dOut)
    dh = torch.empty(Ep, 1408, device=dev, dtype=torch.float16)
    ddinv = torch.zeros(E, 81, device=dev, dtype=torch.float32)
    ts = [sz, sg, dinv, tgt, orig, Wt, ct, dh, ddinv]
    for t in ts:
        assert t.is_contiguous()
    lib.s1_launch(*[ctypes.c_void_p(t.data_ptr()) for t in ts], ctypes.c_int(Ep), ctypes.c_int(dOut.shape[0]),
                  ctypes.c_void_p(cnt.data_ptr() if cnt is not None else None),
                  ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return dh, ddinv
