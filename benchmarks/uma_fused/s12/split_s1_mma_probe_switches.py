"""Round-3 S1 with mma.sync tensor cores (design NOTES_BWD R2.11), same interface as split_s1_cu.s1_cu.

One warp = 16 consecutive packed edges (block = 8 warps = one 128-edge tile). The 16 rows form runs of equal
target node (found with __match_any_sync; a node appearing twice is one "run" = row mask). Per 32-channel chunk q,
per z-row R (m-block m), per run (node nd):
    P_m [16 e x 16 pairs] += z_R[16 e x 32 h] . Wt[nd, pairs, R-slice]^T       (B = Wt rows: h contiguous, LDG.32)
    dz_R[16 e x 32 h]     += Coef_m[16 e x 16 pairs] . Wt[nd, pairs, R-slice]  (B = movmatrix.trans of the same regs)
A rows of other runs are zeroed (coef / z masked), so every row only sees its own target's Wt.
Epilogue per (q, R): dzp = dz * act'(zp) -> dh, dsg[gate] += dz * zp; per gate group dgate -> dh.
dDinv = P (+ ct for m0) after all chunks. FP16 operands, fp32 accumulate, fixed order -> deterministic.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

from dynamis_model.nnp.uma_fused.reference import GATE_IDX, M_PERM
from dynamis_model.nnp.uma_fused.split_s1 import BLK, LB, LB_START, LB_SUMK, M_ROWS, PAIRS, ROFF, s0_wt_lb

MMA_MINB = int(os.environ.get("S1M_MINB", "2"))
ABL = int(os.environ.get("S1M_ABL", "0"))      # timing ablation bits: 1 Wt loads, 2 zp/g loads, 4 dh stores, 8 mma, 16 movmatrix, 32 dDinv stores, 64 coef loads
CPA = int(os.environ.get("S1M_CPA", "0"))     # zp / g staged per 16-ch chunk in SMEM by cp.async (double buffer), KK=1 only
EF = int(os.environ.get("S1M_EF", "1"))       # streamed zp / g loads: L1 no_allocate + L2 evict_first; dh stores .cs
KK = int(os.environ.get("S1M_KK", "1"))          # 16-channel k-chunks per q iteration (chunk = 16 KK channels)
SR = int(os.environ.get("S1M_SR", "0"))        # separate code path for warps whose 16 edges have ONE target (no row masks)
H2 = int(os.environ.get("S1M_H2", "1"))        # z = zp * g as one HMUL2 (bitwise equal to fp32 mul + rn)
SINGLE = [False]
BT = int(os.environ.get("S1M_BT", "128"))      # threads per block (warps x 16 edges)
NQ = 8 // KK
MAXREG = int(os.environ.get("S1M_MAXREG", "0"))  # kern: __maxnreg__ (e.g. 112 -> 18 warps / SM)
DEF = int(os.environ.get("S1M_DEF", "0"))      # kern: dinv (coef) loads L1::no_allocate + L2 evict_first
WEL = int(os.environ.get("S1M_WEL", "1"))      # kern: Wt (B fragment) loads with an L2 evict_last policy
CPR_ENV = os.environ.get("S1M_CPR")
CPW16 = int(os.environ.get("S1M_CPW16", "1"))  # kern: CPR16 + first-run Wt words by one 16 B cp.async per lane
CPW2 = int(os.environ.get("S1M_CPW2", "1"))    # s1b: second run's Wt words also prefetched by cp.async (needs CPW16)
GRR = int(os.environ.get("S1M_GRR", "1"))      # s1b: dgate epilogue reuses the gate words of the group's last row (rows 5 / 8) instead of reloading
U2 = int(os.environ.get("S1M_U2", "0"))
ZPOL = int(os.environ.get("S1M_ZPOL", "0"))    # s1b: zp / gate cp.async.cg with the L2 evict_first policy (0: plain)
WPOL = int(os.environ.get("S1M_WPOL", "0"))    # s1b: Wt cp.async with the L2 evict_last policy (0: plain)
DDS = int(os.environ.get("S1M_DDS", "0"))      # s1b: dDinv rows staged in SMEM, written as full coalesced rows (zeros incl.) -> torch.empty, no memset
GKEEP = int(os.environ.get("S1M_GKEEP", "1"))  # s1b: gate words copied once per q (rows 1 / 2) and kept in registers for the group        # s1b: runs 1/2 straight-line code (no per-row run loop unless >= 3 targets)
CPR16 = int(os.environ.get("S1M_CPR16", "1"))  # kern: CPR zp / gate rows by one 16 B cp.async.cg per lane (+ __syncwarp), not 8 x 4 B
BUFB = 1536
CPR = 0                                        # set per build in _lib(): S1M_CPR if given, else = DHP (on with DHP)      # kern: next z-row's zp / g / first-run Wt words prefetched into SMEM by cp.async (KK=1)
ZOFF = int(os.environ.get("S1M_ZOFF", "0"))    # kern: kernel writes the 46 off-block zeros itself -> dDinv torch.empty (no memset)
QU = int(os.environ.get("S1M_QU", "1"))        # kern: q-loop unroll factor
DHP_ENV = os.environ.get("S1M_DHP", "auto")     # "auto": permuted-dh kernel iff the wrapper set s1w.dh_perm (it then permuted W16)
DHP = 0                                        # set per build in _lib()      # kern: dh columns permuted inside every 16-block (lane t: 2t,2t+1,8+2t,9+2t at 4t..4t+3)
                                               # -> one 8 B store per (row, 16-block) instead of two 4 B; S2 must use dh_perm_rows(W)
STCS = int(os.environ.get("S1M_STCS", "-1"))   # kern: dh stores .cs (default = EF)
NBLK = int(os.environ.get("S1M_NBLK", "0"))    # kern: explicit min blocks / SM for __launch_bounds__ (overrides MINB)
SMPAD = int(os.environ.get("S1M_SMPAD", "0"))
GW = int(os.environ.get("S1M_GW", "0"))        # s12 probe: extra 'GEMM-side' warps per block (W L2 stream by bulk TMA + da HBM writes)
GMODE = int(os.environ.get("S1M_GMODE", "3"))  # s12 probe: 1 S1 warps only, 2 G warps only, 3 both (needs S1M_GW)
GNST = int(os.environ.get("S1M_GNST", "4"))    # s12 probe: G ring stages (16 KB each)  # s12: probe only: extra dynamic SMEM bytes per block (limits blocks / SM = occupancy probe)
M_OF = [0, 0, 0, 1, 1, 1, 1, 2, 2]


def _tables():
    lbs, off, st, goff = [], [], [], []
    for m in range(3):
        for p in range(16):
            if p < len(PAIRS[m]):
                i, Rp = PAIRS[m][p]
                lb = LB[M_PERM[Rp]]
                lo, hi = BLK[lb]
                lbs.append(LB_START[lb])
                off.append((i - lo) * LB_SUMK[lb] + ROFF[Rp])
                st.append((hi - lo) * LB_SUMK[lb])
                goff.append(i * 9 + M_PERM[Rp])
            else:
                lbs.append(0), off.append(0), st.append(0), goff.append(-1)
    return lbs, off, st, goff


def _gen():
    lbs, off, st, goff = _tables()
    o = []
    w = o.append
    w(f"#define S1M_DEF {DEF}\n#define S1M_WEL {WEL}\n#define S1M_ZPOL {ZPOL}\n#define S1M_WPOL {WPOL}\n")
    w(f"#define S1M_STCS {EF if STCS < 0 else STCS}\n#define S1M_EF {EF}\n#define S1M_ABL {ABL}\n#include <cuda_fp16.h>\n#include <cstdint>\n")
    w("__constant__ int T_LBS[48] = {" + ",".join(map(str, lbs)) + "};\n")
    w("__constant__ int T_OFF[48] = {" + ",".join(map(str, off)) + "};\n")
    w("__constant__ int T_STR[48] = {" + ",".join(map(str, st)) + "};\n")
    w("__constant__ int T_GOFF[48] = {" + ",".join(map(str, goff)) + "};\n")
    offblk = [k for k in range(81) if k not in set(g for g in goff if g >= 0)]
    assert len(offblk) == 46, len(offblk)
    w("__constant__ int T_ZOFF[46] = {" + ",".join(map(str, offblk)) + "};\n")
    w(r"""
#define S1M_ABL_DUMMY 0
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if S1M_ABL & 8
  c[0] += __uint_as_float(a0 ^ b0); c[1] += __uint_as_float(a1 ^ b1); c[2] += __uint_as_float(a2); c[3] += __uint_as_float(a3); return;
#endif
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movT(uint32_t a) {
#if S1M_ABL & 16
  return a;
#endif
  uint32_t d; asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a)); return d;
}
__device__ __forceinline__ uint32_t pk(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 upk(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }
#define ld32(p) ld32_(p, POL_EL)
__device__ __forceinline__ uint32_t ld32_(const __half* p, uint64_t pol) {
#if S1M_WEL
  uint32_t v; asm("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol)); return v;
#else
  return __ldg(reinterpret_cast<const unsigned int*>(p));
#endif
}
#define cpz4(s, g) cpz4_(s, g, POL_EF)
__device__ __forceinline__ void cpz4_(unsigned s, const void* g, uint64_t pol) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;" :: "r"(s), "l"(g), "l"(pol) : "memory"); }
#define cpz16(s, g) cpz16_(s, g, POL_EF)
__device__ __forceinline__ void cpz16_(unsigned s, const void* g, uint64_t pol) {
#if S1M_ZPOL
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "l"(pol) : "memory"); }
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g) : "memory"); }
#endif
#define cpw16(s, g) cpw16_(s, g, POL_EL)
__device__ __forceinline__ void cpw16_(unsigned s, const void* g, uint64_t pol) {
#if S1M_WPOL
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "l"(pol) : "memory"); }
#else
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g) : "memory"); }
#endif
#define cpw4(s, g) cpw4_(s, g, POL_EL)
__device__ __forceinline__ void cpw4_(unsigned s, const void* g, uint64_t pol) {
#if S1M_WPOL
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;" :: "r"(s), "l"(g), "l"(pol) : "memory"); }
#else
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(g) : "memory"); }
#endif
#define ldcoef(p) ldcoef_(p, POL_EF)
__device__ __forceinline__ float ldcoef_(const float* p, uint64_t pol) {
#if S1M_DEF
  float v; asm("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(pol)); return v;
#else
  return __ldg(p);
#endif
}
#define lds32(p) lds32_(p, POL_EF)
__device__ __forceinline__ uint32_t lds32_(const __half* p, uint64_t pol) {
#if S1M_ABL & 2
  return (uint32_t)(size_t)p & 0x3bff3bffu;
#endif
#if S1M_EF == 1
  uint32_t v; asm("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol)); return v;
#elif S1M_EF == 2
  return __ldcs(reinterpret_cast<const unsigned int*>(p));
#else
  return __ldg(reinterpret_cast<const unsigned int*>(p));
#endif
}
__device__ __forceinline__ void sts32(__half* p, uint32_t v) {
#if S1M_ABL & 4
  if (v == 0x12345679u) *reinterpret_cast<uint32_t*>(p) = v;
  return;
#endif
#if S1M_STCS
  __stcs(reinterpret_cast<unsigned int*>(p), v);
#else
  *reinterpret_cast<uint32_t*>(p) = v;
#endif
}
__device__ __forceinline__ void sts64(__half* p, uint32_t a, uint32_t b) {
#if S1M_ABL & 4
  if (a == 0x12345679u) *reinterpret_cast<uint32_t*>(p) = b;
  return;
#endif
#if S1M_STCS
  __stcs(reinterpret_cast<uint2*>(p), make_uint2(a, b));
#else
  *reinterpret_cast<uint2*>(p) = make_uint2(a, b);
#endif
}
__device__ __forceinline__ void cpa_issue(__half* sb, const __half* zsrc, const __half* gsrc, int cg, int q, int el) {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  #pragma unroll
  for (int k = 0; k < 11; ++k) {
    const int col = (k < 9 ? k * 128 : (k - 9) * 128) + 16 * q + 8 * cg;
    const __half* src = (k < 9 ? zsrc : gsrc) + (col >> 3) * 1024;
    const unsigned dst = (unsigned)__cvta_generic_to_shared(sb + (k * 16 + el) * 16 + cg * 8);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol));
  }
  asm volatile("cp.async.commit_group;");
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
""")
    nblk = NBLK if NBLK else (MMA_MINB * 256 // BT if MMA_MINB else 0)
    w((f"__global__ void __maxnreg__({MAXREG}" if MAXREG else f"__global__ void __launch_bounds__({BT}") + (f", {nblk}" if nblk and not MAXREG else "") + ") s1m(const __half* __restrict__ sz, const __half* __restrict__ sg,\n"
      "  const float* __restrict__ dinv, const int* __restrict__ tgt, const int* __restrict__ orig,\n"
      "  const __half* __restrict__ wt, const float* __restrict__ ct, __half* __restrict__ dh,\n"
      "  float* __restrict__ ddinv, int Ep, int N, const int* __restrict__ cnt) {\n")
    w("  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n"
      "  const unsigned F = 0xffffffffu;\n"
      "  uint64_t POL_EF, POL_EL;\n"
      "  asm volatile(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\" : \"=l\"(POL_EF));\n"
      "  asm volatile(\"createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\" : \"=l\"(POL_EL));\n"
      f"  const long e0 = (long)blockIdx.x * {BT // 2} + warp * 16;\n"
      "  if (e0 >= Ep) return;\n"
      "  if (cnt != nullptr && e0 >= (long)cnt[0] * 128) return;   // capacity padding tiles\n"
      "  const int tL = tgt[e0 + (lane & 15)];\n  const int oL = orig[e0 + (lane & 15)];\n"
      "  const int tg = __shfl_sync(F, tL, g), tg8 = __shfl_sync(F, tL, g + 8);\n"
      "  const unsigned mm = __match_any_sync(F, tL);\n"
      "  unsigned leaders = __ballot_sync(F, (__ffs(mm) - 1) == lane) & 0xffffu;\n"
      + ("  leaders &= (0u - leaders);\n" if ABL & 256 else "") +
      "  const int nd0 = __shfl_sync(F, tL, __ffs(leaders) - 1);\n"
      "  const unsigned lead2 = leaders & (leaders - 1);\n  const bool has2 = lead2 != 0;\n  const unsigned lead3 = lead2 & (lead2 - 1);\n"
      "  const int nd1 = __shfl_sync(F, tL, has2 ? __ffs(lead2) - 1 : __ffs(leaders) - 1);\n"
      "  const long eg = e0 + g, eg8 = e0 + g + 8;\n"
      "  const __half* const zgp = sz + (eg >> 7) * (128 * 1152) + (eg & 127) * 8;\n"
      "  const __half* const ggp = sg + (eg >> 7) * (128 * 256) + (eg & 127) * 8;\n"
      "  __half* const dhp = dh + eg * 1408;\n")
    if CPA:
        assert KK == 1
        w("  extern __shared__ uint4 smraw[];\n"
          "  __half* const sbase = reinterpret_cast<__half*>(smraw) + warp * 5632;\n"
          "  const long ec = e0 + (lane & 15);\n"
          "  const __half* const zsrc = sz + (ec >> 7) * (128 * 1152) + (ec & 127) * 8;\n"
          "  const __half* const gsrc = sg + (ec >> 7) * (128 * 256) + (ec & 127) * 8;\n"
          "  cpa_issue(sbase, zsrc, gsrc, lane >> 4, 0, lane & 15);\n")

    # coef A fragments per m-block: reg j: (row g | g+8) x pairs (2t,2t+1) + 8*(j>=2)
    for m in range(3):
        for j in range(4):
            row = "eg8" if j & 1 else "eg"
            k = f"{m * 16} + 2 * t + {8 if j >= 2 else 0}"
            w(f"  uint32_t cf{m}_{j};\n  {{ const int k0 = T_GOFF[{k}], k1 = T_GOFF[{k} + 1];\n"
              f"    cf{m}_{j} = " + ("(uint32_t)(k0 * 77 + k1 + t)" if ABL & 64 else f"pk(k0 >= 0 ? ldcoef(dinv + {row} * 81 + k0) : 0.f, k1 >= 0 ? ldcoef(dinv + {row} * 81 + k1) : 0.f)") + "; }\n")
    # per (m, pt) Wt pair base / node stride for pair p = 8 pt + g (stride 0 + base -1 marks padding pairs)
    for m in range(3):
        for pt in range(2):
            w(f"  const int wb{m}{pt} = T_GOFF[{m * 16 + pt * 8} + g] >= 0 ? N * T_LBS[{m * 16 + pt * 8} + g] + T_OFF[{m * 16 + pt * 8} + g] : N * 14208;   // padding pair -> zero tail\n"
              f"  const int ws{m}{pt} = T_STR[{m * 16 + pt * 8} + g];\n")
            w(f"  float P{m}{pt}[4] = {{0.f, 0.f, 0.f, 0.f}};\n")
    PF = int(os.environ.get("S1M_PF", "0"))
    ROWSEQ = [0, 1, 3, 5, 2, 4, 6, 7, 8]

    def cpr_buf(i):
        """SMEM buffer of the row at sequence index i (step q*9 + i)"""
        if CPR == 1:
            return f"((q + {i}) & 1)"
        nb = CPR + 1               # buffer of step q*9 + i
        if 9 % nb == 0:
            return str(i % nb)
        return f"((q * {9 % nb} + {i}) % {nb})"

    def cpr_issue(Rn, nq, par):
        """cp.async of row Rn (q + nq) into buffer par: words 0-3 zp, 4-7 gate, 8-11 Wt B (pt, half)"""
        m = M_OF[Rn]
        rr = Rn - M_ROWS[m][0]
        gi = None if Rn == 0 else GATE_IDX[Rn - 1]
        w(f"    {{ const unsigned sb_ = cpa + ({par}) * {BUFB};\n"
          f"      const __half* zb_ = zgp + 2 * t + (q + {nq}) * 2048; const __half* gb_ = ggp + 2 * t + (q + {nq}) * 2048;\n"
          f"      const __half* wb_ = wt + 16 * (q + {nq}) + 2 * t;\n")
        if CPR16:
            # lane L: edge e0 + (L & 15), column group (L >> 4): 16 B; smem [cg][edge][8 halves] (512 B per row)
            w(f"      cpz16(sb_ - lane * 4 + lane * 16, z16 + (q + {nq}) * 2048 + {Rn * 16 * 1024});\n")
            if Rn and (not GKEEP or Rn in (1, 2)):
                w(f"      cpz16(sb_ - lane * 4 + 512 + lane * 16, g16 + (q + {nq}) * 2048 + {gi * 16 * 1024});\n")
        else:
            for j in range(4):
                w(f"      cpz4(sb_ + {j * 128}, zb_ + {(Rn * 16 + (1 if j >= 2 else 0)) * 1024 + (64 if j & 1 else 0)});\n")
            if Rn:
                for j in range(4):
                    w(f"      cpz4(sb_ + {(4 + j) * 128}, gb_ + {(gi * 16 + (1 if j >= 2 else 0)) * 1024 + (64 if j & 1 else 0)});\n")
        if CPW16:
            # lane L: pt = L >> 4, pair g' = (L >> 1) & 7, half (L & 1): 16 B; smem 1024 + L * 16
            w(f"      cpw16(sb_ - lane * 4 + 1024 + lane * 16, wt + 16 * (q + {nq}) + (lane & 1) * 8 + (nd0 * wsL{m} + wbL{m}) + {rr * 128});\n")
            if CPW2:
                w(f"      cpw16(sb_ - lane * 4 + 1536 + lane * 16, wt + 16 * (q + {nq}) + (lane & 1) * 8 + (nd1 * wsL{m} + wbL{m}) + {rr * 128});\n")
        else:
            for pt in range(2):
                w(f"      {{ const __half* wp = wb_ + (nd0 * ws{m}{pt} + wb{m}{pt}) + {rr * 128};\n"
                  f"        cpw4(sb_ + {(8 + 2 * pt) * 128}, wp); cpw4(sb_ + {(9 + 2 * pt) * 128}, wp + 8); }}\n")
        w("    }\n")

    if CPR:
        assert KK == 1 and not CPA and not PF and not SR
        w("  extern __shared__ uint32_t s1smem[];\n"
          f"  const uint32_t* const cpb = s1smem + warp * {BUFB // 4 * (CPR + 1)} + lane;\n"
          f"  const unsigned cpa = (unsigned)__cvta_generic_to_shared(s1smem + warp * {BUFB // 4 * (CPR + 1)}) + lane * 4;\n")
        if CPW16:
            assert CPR16
            for m in range(3):
                w(f"  int wbL{m}, wsL{m};\n  {{ const int ix = {m * 16} + (lane >> 4) * 8 + ((lane >> 1) & 7);\n"
                  f"    wbL{m} = T_GOFF[ix] >= 0 ? N * T_LBS[ix] + T_OFF[ix] : N * 14208; wsL{m} = T_STR[ix]; }}\n")
        if CPR16:
            w("  const long e16 = e0 + (lane & 15);\n"
              "  const __half* const z16 = sz + (e16 >> 7) * (128 * 1152) + (e16 & 127) * 8 + (lane >> 4) * 1024;\n"
              "  const __half* const g16 = sg + (e16 >> 7) * (128 * 256) + (e16 & 127) * 8 + (lane >> 4) * 1024;\n"
              "  const unsigned char* const cpbb = reinterpret_cast<const unsigned char*>(s1smem + warp * " + str(BUFB // 4 * (CPR + 1)) + ");\n")
        w("  { const int q = 0;\n")
        for i0 in range(CPR):
            cpr_issue(ROWSEQ[i0], 0, cpr_buf(i0))
            w("    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n")
        w("  }\n")

    def load(R):
        """issue the loads of z-row R (zp, gate, B of the first run) into q-scope registers"""
        m = M_OF[R]
        rr = R - M_ROWS[m][0]
        gi = None if R == 0 else GATE_IDX[R - 1]
        w(f"    uint32_t zq{R}[{KK}][4], gq{R}[{KK}][4], Bf{R}[2][{KK}][2];\n")
        if CPR:
            i = ROWSEQ.index(R)
            i2 = i + CPR
            if CPR16:
                w("    __syncwarp();\n")
            if i2 < 9:
                cpr_issue(ROWSEQ[i2], 0, cpr_buf(i2))
            else:
                w(f"    if (q + 1 < {NQ}) {{\n")
                cpr_issue(ROWSEQ[i2 - 9], 1, cpr_buf(i2))
                w("    }\n")
            w("    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n"
              f"    asm volatile(\"cp.async.wait_group {CPR};\" ::: \"memory\");\n")
            if CPR16:
                w("    __syncwarp();\n")
            w(f"    {{ const uint32_t* bb = cpb + {cpr_buf(i)} * {BUFB // 4};\n")
            if CPR16:
                w(f"      const unsigned char* b8 = cpbb + {cpr_buf(i)} * {BUFB} + 4 * t;\n")
                for j in range(4):
                    off = (256 if j >= 2 else 0) + (8 * 16 if j & 1 else 0)
                    w(f"      zq{R}[0][{j}] = *reinterpret_cast<const uint32_t*>(b8 + g * 16 + {off});\n")
                    if R and GKEEP and R not in (1, 2):
                        w(f"      gq{R}[0][{j}] = gq{1 + GATE_IDX[R - 1]}[0][{j}];\n")
                    elif R:
                        w(f"      gq{R}[0][{j}] = *reinterpret_cast<const uint32_t*>(b8 + 512 + g * 16 + {off});\n")
            else:
                for j in range(4):
                    w(f"      zq{R}[0][{j}] = bb[{j * 32}];\n")
                if R:
                    for j in range(4):
                        w(f"      gq{R}[0][{j}] = bb[{(4 + j) * 32}];\n")
            for pt in range(2):
                if CPW16:
                    w(f"      Bf{R}[{pt}][0][0] = *reinterpret_cast<const uint32_t*>(b8 + 1024 + ({pt * 8} + g) * 32);"
                      f" Bf{R}[{pt}][0][1] = *reinterpret_cast<const uint32_t*>(b8 + 1024 + ({pt * 8} + g) * 32 + 16);\n")
                else:
                    w(f"      Bf{R}[{pt}][0][0] = bb[{(8 + 2 * pt) * 32}]; Bf{R}[{pt}][0][1] = bb[{(9 + 2 * pt) * 32}];\n")
            w("    }\n")
            return
        w(f"    #pragma unroll\n    for (int kk = 0; kk < {KK}; ++kk) {{\n"
          "      #pragma unroll\n      for (int j = 0; j < 4; ++j) {\n"
          f"        const int h = {16*KK} * q + 16 * kk + 2 * t + (j >= 2 ? 8 : 0);\n"
          + (f"        zq{R}[kk][j] = *reinterpret_cast<const uint32_t*>(sb + ({R * 16} + g + 8 * (j & 1)) * 16 + 2 * t + (j >= 2 ? 8 : 0));\n" if CPA else
          f"        zq{R}[kk][j] = lds32(zq_b + ({R * 16} + 2 * kk + (j >= 2)) * 1024 + ((j & 1) ? 64 : 0));\n"))
        if R:
            w(f"        gq{R}[kk][j] = *reinterpret_cast<const uint32_t*>(sb + ({(9 + gi) * 16} + g + 8 * (j & 1)) * 16 + 2 * t + (j >= 2 ? 8 : 0));\n" if CPA else
              f"        gq{R}[kk][j] = lds32(gq_b + ({gi * 16} + 2 * kk + (j >= 2)) * 1024 + ((j & 1) ? 64 : 0));\n")
        w("      }\n    }\n")
        for pt in range(2):
            w(f"    {{ const __half* wp = wt_b + (nd0 * ws{m}{pt} + wb{m}{pt}) + {rr * 128};\n"
              f"      #pragma unroll\n      for (int kk = 0; kk < {KK}; ++kk) {{\n"
              f"        Bf{R}[{pt}][kk][0] = " + ("(uint32_t)(size_t)wp" if ABL & 1 else "ld32(wp + 16 * kk)") + ";\n"
              f"        Bf{R}[{pt}][kk][1] = " + ("(uint32_t)(size_t)wp ^ 7u" if ABL & 1 else "ld32(wp + 16 * kk + 8)") + ";\n"
              "      }\n    }\n")

    def row_body(R):
        m = M_OF[R]
        rr = R - M_ROWS[m][0]
        gi = None if R == 0 else GATE_IDX[R - 1]
        w(f"    {{ // z-row {R} (m{m}, rr {rr})\n")
        w(f"      uint32_t za[{KK}][4]; float dz[{2*KK}][4];\n      uint32_t (&zq)[{KK}][4] = zq{R}; uint32_t (&gq)[{KK}][4] = gq{R};\n")
        w("      #pragma unroll\n      " + f"for (int a = 0; a < {2*KK}; ++a)" + " { dz[a][0] = dz[a][1] = dz[a][2] = dz[a][3] = 0.f; }\n")
        w("      #pragma unroll\n      " + f"for (int kk = 0; kk < {KK}; ++kk)" + " {\n"
          "        #pragma unroll\n        for (int j = 0; j < 4; ++j) {\n")
        if R == 0:
            w("          const float2 zf = upk(zq[kk][j]); const float2 gf = make_float2(sigm(zf.x), sigm(zf.y));\n")
        else:
            if H2:
                w("          { __half2 zz = __hmul2(*reinterpret_cast<__half2*>(&zq[kk][j]), *reinterpret_cast<__half2*>(&gq[kk][j])); za[kk][j] = *reinterpret_cast<uint32_t*>(&zz); }\n")
            else:
                w("          const float2 zf = upk(zq[kk][j]), gf = upk(gq[kk][j]);\n")
        if R == 0 or not H2:
            w("          za[kk][j] = pk(zf.x * gf.x, zf.y * gf.y);\n")
        w("        }\n      }\n")
        if U2 and CPR and CPW16 and CPW2 and KK == 1 and not SINGLE[0]:
            # s1b: runs 1 and 2 straight-line (run 2 always issued, masks false without a 2nd target), loop only for runs >= 3
            def mmablk(r0, r1, bsrc):
                w(f"      {{ const bool r0 = {r0}, r1 = {r1};\n"
                  f"        const uint32_t a0 = r0 ? cf{m}_0 : 0u, a1 = r1 ? cf{m}_1 : 0u, a2 = r0 ? cf{m}_2 : 0u, a3 = r1 ? cf{m}_3 : 0u;\n"
                  "        uint32_t B[2][1][2];\n" + bsrc +
                  "        const uint32_t z0 = r0 ? za[0][0] : 0u, z1 = r1 ? za[0][1] : 0u, z2 = r0 ? za[0][2] : 0u, z3 = r1 ? za[0][3] : 0u;\n"
                  f"        mma(P{m}0, z0, z1, z2, z3, B[0][0][0], B[0][0][1]);\n"
                  f"        mma(P{m}1, z0, z1, z2, z3, B[1][0][0], B[1][0][1]);\n"
                  "        #pragma unroll\n        for (int hf = 0; hf < 2; ++hf)\n"
                  "          mma(dz[hf], a0, a1, a2, a3, movT(B[0][0][hf]), movT(B[1][0][hf]));\n      }\n")
            mmablk("tg == nd0", "tg8 == nd0",
                   f"        B[0][0][0] = Bf{R}[0][0][0]; B[0][0][1] = Bf{R}[0][0][1]; B[1][0][0] = Bf{R}[1][0][0]; B[1][0][1] = Bf{R}[1][0][1];\n")
            i = ROWSEQ.index(R)
            b2 = f"        {{ const unsigned char* b2 = cpbb + {cpr_buf(i)} * {BUFB} + 4 * t + 1536;\n"
            for pt in range(2):
                b2 += (f"          B[{pt}][0][0] = *reinterpret_cast<const uint32_t*>(b2 + ({pt * 8} + g) * 32);"
                       f" B[{pt}][0][1] = *reinterpret_cast<const uint32_t*>(b2 + ({pt * 8} + g) * 32 + 16);\n")
            b2 += "        }\n"
            mmablk("has2 && tg == nd1", "has2 && tg8 == nd1", b2)
            w("      if (lead3) {\n      unsigned lm = lead3;\n      while (lm) {\n"
              "        const int b = __ffs(lm) - 1; lm &= lm - 1;\n"
              "        const int nd = __shfl_sync(F, tL, b);\n")
            bg = ""
            for pt in range(2):
                bg += (f"        {{ const __half* wp = wt_b + (nd * ws{m}{pt} + wb{m}{pt}) + {rr * 128};\n"
                       f"          B[{pt}][0][0] = ld32(wp); B[{pt}][0][1] = ld32(wp + 8); }}\n")
            mmablk("tg == nd", "tg8 == nd", bg)
            w("      }\n      }\n")
        else:
            if SINGLE[0]:
                w("      {\n        const bool firstrun = true, secondrun = false; const int nd = nd0; const bool r0 = true, r1 = true;\n")
            else:
                w("      unsigned lm = leaders;\n      while (lm) {\n"
                  "        const int b = __ffs(lm) - 1; const bool firstrun = lm == leaders, secondrun = lm == lead2; lm &= lm - 1;\n"
                  "        const int nd = __shfl_sync(F, tL, b);\n"
                  "        const bool r0 = tg == nd, r1 = tg8 == nd;\n")
            w(
              f"        const uint32_t a0 = r0 ? cf{m}_0 : 0u, a1 = r1 ? cf{m}_1 : 0u, a2 = r0 ? cf{m}_2 : 0u, a3 = r1 ? cf{m}_3 : 0u;\n"
              "        " + f"uint32_t B[2][{KK}][2];" + "\n")
            w(f"        if (firstrun{' || true' if ABL & 128 else ''}) {{\n          #pragma unroll\n          for (int kk = 0; kk < {KK}; ++kk) {{ B[0][kk][0] = Bf{R}[0][kk][0]; B[0][kk][1] = Bf{R}[0][kk][1]; B[1][kk][0] = Bf{R}[1][kk][0]; B[1][kk][1] = Bf{R}[1][kk][1]; }}\n        }} else ")
            if CPR and CPW16 and CPW2:
                i = ROWSEQ.index(R)
                w(f"if (secondrun) {{\n          const unsigned char* b2 = cpbb + {cpr_buf(i)} * {BUFB} + 4 * t + 1536;\n")
                for pt in range(2):
                    w(f"          B[{pt}][0][0] = *reinterpret_cast<const uint32_t*>(b2 + ({pt * 8} + g) * 32);"
                      f" B[{pt}][0][1] = *reinterpret_cast<const uint32_t*>(b2 + ({pt * 8} + g) * 32 + 16);\n")
                w("        } else ")
            w("{\n")
            for pt in range(2):
                w(f"        {{ const __half* wp = wt_b + (nd * ws{m}{pt} + wb{m}{pt}) + {rr * 128};\n"
                  "          #pragma unroll\n          " + f"for (int kk = 0; kk < {KK}; ++kk)" + " {\n"
                  f"            B[{pt}][kk][0] = " + ("(uint32_t)(size_t)wp" if ABL & 1 else "ld32(wp + 16 * kk)") + ";\n"
                  f"            B[{pt}][kk][1] = " + ("(uint32_t)(size_t)wp ^ 7u" if ABL & 1 else "ld32(wp + 16 * kk + 8)") + ";\n"
                  "          }\n        }\n")
            w("        }\n")
            w("        #pragma unroll\n        " + f"for (int kk = 0; kk < {KK}; ++kk)" + " {\n"
              "          const uint32_t z0 = r0 ? za[kk][0] : 0u, z1 = r1 ? za[kk][1] : 0u, z2 = r0 ? za[kk][2] : 0u, z3 = r1 ? za[kk][3] : 0u;\n"
              f"          mma(P{m}0, z0, z1, z2, z3, B[0][kk][0], B[0][kk][1]);\n"
              f"          mma(P{m}1, z0, z1, z2, z3, B[1][kk][0], B[1][kk][1]);\n"
              "          #pragma unroll\n          for (int hf = 0; hf < 2; ++hf)\n"
              "            mma(dz[2 * kk + hf], a0, a1, a2, a3, movT(B[0][kk][hf]), movT(B[1][kk][hf]));\n"
              "        }\n      }\n")
        # epilogue: dz[2kk+hf][0..1] row g <-> zp[kk][2hf], [2..3] row g8 <-> zp[kk][2hf+1]
        w("      #pragma unroll\n      " + f"for (int kk = 0; kk < {KK}; ++kk)" + " {\n"
          "        uint32_t ow[2][2];\n"
          "        #pragma unroll\n        for (int hf = 0; hf < 2; ++hf) {\n"
          "          " + f"const int h = {16*KK} * q + 16 * kk + 8 * hf + 2 * t;\n"
          "          #pragma unroll\n          for (int rw = 0; rw < 2; ++rw) {\n"
          "            const float2 z = upk(zq[kk][2 * hf + rw]);\n"
          "            const float d0 = dz[2 * kk + hf][2 * rw], d1 = dz[2 * kk + hf][2 * rw + 1];\n")
        if R == 0:
            w("            const float2 s = make_float2(sigm(z.x), sigm(z.y));\n")
            w("            const float o0 = d0 * s.x * (1.f + z.x * (1.f - s.x)), o1 = d1 * s.y * (1.f + z.y * (1.f - s.y));\n")
        else:
            w("            const float2 s = upk(gq[kk][2 * hf + rw]);\n")
            w("            const float o0 = d0 * s.x, o1 = d1 * s.y;\n")
            first = R in (1, 2)
            if first:
                w("            dsg[2 * kk + hf][2 * rw] = d0 * z.x; dsg[2 * kk + hf][2 * rw + 1] = d1 * z.y;\n")
            else:
                w("            dsg[2 * kk + hf][2 * rw] += d0 * z.x; dsg[2 * kk + hf][2 * rw + 1] += d1 * z.y;\n")
        if DHP:
            w("            ow[hf][rw] = pk(o0, o1);\n          }\n        }\n"
              "        #pragma unroll\n        for (int rw = 0; rw < 2; ++rw)\n"
              f"          sts64(dh_b + (rw ? 8 * 1408 : 0) + {256 + R * 128} + 16 * kk, ow[0][rw], ow[1][rw]);\n      }}\n    }}\n")
        else:
            w(f"            sts32(dh_b + (rw ? 8 * 1408 : 0) + {256 + R * 128} + 16 * kk + 8 * hf, pk(o0, o1));\n"
              "          }\n        }\n      }\n    }\n")

    def gate_out(gi):
        w("    #pragma unroll\n    " + f"for (int kk = 0; kk < {KK}; ++kk)" + " {\n"
          "      uint32_t ow[2][2];\n"
          "      #pragma unroll\n      for (int hf = 0; hf < 2; ++hf) {\n"
          "        " + f"const int h = {16*KK} * q + 16 * kk + 8 * hf + 2 * t;\n"
          "        #pragma unroll\n        for (int rw = 0; rw < 2; ++rw) {\n"
          + (f"          const float2 s = upk(*reinterpret_cast<const uint32_t*>(sb + ({(9 + gi) * 16} + g + 8 * rw) * 16 + 2 * t + 8 * hf));\n" if CPA else
             f"          const float2 s = upk(gq{5 if gi == 0 else 8}[kk][2 * hf + rw]);\n" if (GRR and CPR) else
          f"          const float2 s = upk(lds32(gq_b + ({gi * 16} + 2 * kk + hf) * 1024 + (rw ? 64 : 0)));\n")
          + "          const float o0 = dsg[2 * kk + hf][2 * rw] * s.x * (1.f - s.x), o1 = dsg[2 * kk + hf][2 * rw + 1] * s.y * (1.f - s.y);\n"
          + ("          ow[hf][rw] = pk(o0, o1);\n        }\n      }\n"
             "      #pragma unroll\n      for (int rw = 0; rw < 2; ++rw)\n"
             f"        sts64(dh_b + (rw ? 8 * 1408 : 0) + {gi * 128} + 16 * kk, ow[0][rw], ow[1][rw]);\n    }}\n" if DHP else
          f"          sts32(dh_b + (rw ? 8 * 1408 : 0) + {gi * 128} + 16 * kk + 8 * hf, pk(o0, o1));\n"
          "        }\n      }\n    }\n"))

    def qhead():
        w(f"  #pragma unroll {QU}\n  " + f"for (int q = 0; q < {NQ}; ++q)" + " {\n")
        w("    " + f"float dsg[{2*KK}][4];" + "\n")
        w(f"    const __half* const zq_b = zgp + 2 * t + q * {2 * KK * 1024};\n    const __half* const gq_b = ggp + 2 * t + q * {2 * KK * 1024};\n"
          f"    __half* const dh_b = dhp + {4 if DHP else 2} * t + {16 * KK} * q;\n    const __half* const wt_b = wt + {16 * KK} * q + 2 * t;\n")
        if CPA:
            w(f"    if (q + 1 < {NQ}) cpa_issue(sbase + ((q + 1) & 1) * 2816, zsrc, gsrc, lane >> 4, q + 1, lane & 15);\n"
              "    else asm volatile(\"cp.async.commit_group;\");\n"
              "    asm volatile(\"cp.async.wait_group 1;\" ::: \"memory\");\n    __syncwarp();\n"
              "    const __half* const sb = sbase + (q & 1) * 2816;\n")

    def qloop():
        qhead()
        order = [0, 1, 3, 5, "g0", 2, 4, 6, 7, 8, "g1"]
        rows = [r for r in order if not isinstance(r, str)]
        if not PF:
            for r in order:
                if isinstance(r, str):
                    gate_out(int(r[1]))
                else:
                    load(r)
                    row_body(r)
        else:
            load(rows[0])
            k = 0
            for r in order:
                if isinstance(r, str):
                    gate_out(int(r[1]))
                    continue
                if k + 1 < len(rows):
                    load(rows[k + 1])
                row_body(r)
                k += 1
        w("    __syncwarp();\n  }\n" if CPA else "  }\n")
    if SR:
        w("  if (__popc(leaders) == 1) {\n")
        SINGLE[0] = True
        qloop()
        w("  } else {\n")
        SINGLE[0] = False
        qloop()
        w("  }\n")
    else:
        qloop()
    # dDinv: P{m}{pt}[0..1] row g pairs 8pt+2t,+1 ; [2..3] row g8
    w("  const int og = __shfl_sync(F, oL, g), og8 = __shfl_sync(F, oL, g + 8);\n")
    if DDS == 2 and CPR:
        # s1b: dDinv rows staged in the (now idle) cp.async ring, 8 rows per pass, written as full coalesced rows
        w(f"  {{ float* sP = reinterpret_cast<float*>(s1smem) + warp * {BUFB // 4 * (CPR + 1)};\n"
          "    asm volatile(\"cp.async.wait_all;\" ::: \"memory\");\n")
        for rw in range(2):
            w("    __syncwarp();\n    for (int k = lane; k < 648; k += 32) sP[k] = 0.f;\n    __syncwarp();\n")
            nn = "tg8" if rw else "tg"
            for m in range(3):
                for pt in range(2):
                    for c in (2 * rw, 2 * rw + 1):
                        pp = f"{pt * 8} + 2 * t + {c & 1}"
                        w(f"    {{ const int k = T_GOFF[{m * 16} + {pp}];\n"
                          f"      if (k >= 0) sP[g * 81 + k] = P{m}{pt}[{c}]"
                          + (f" + __ldg(ct + (long){nn} * 16 + {pp})" if m == 0 else "") + "; }\n")
            w("    __syncwarp();\n"
              "    #pragma unroll 1\n    for (int r = 0; r < 8; ++r) {\n"
              f"      const int eo = __shfl_sync(F, oL, r + {8 * rw});\n"
              "      if (eo >= 0) { float* dst = ddinv + (long)eo * 81;\n"
              "        dst[lane] = sP[r * 81 + lane]; dst[lane + 32] = sP[r * 81 + lane + 32]; if (lane < 17) dst[lane + 64] = sP[r * 81 + lane + 64]; }\n"
              "    }\n")
        w("  }\n")
    elif DDS and CPR:
        # s1b: stage the warp's 16 dDinv rows (81 floats each, off-block zeros included) in SMEM, write full rows coalesced
        w(f"  {{ float* sP = reinterpret_cast<float*>(s1smem) + {BT // 32} * {BUFB // 4 * (CPR + 1)} + warp * 1296;\n"
          "    __syncwarp();\n    for (int k = lane; k < 1296; k += 32) sP[k] = 0.f;\n    __syncwarp();\n")
        for m in range(3):
            for pt in range(2):
                for c in range(4):
                    rw = c >> 1
                    pp = f"{pt * 8} + 2 * t + {c & 1}"
                    nn = "tg8" if rw else "tg"
                    w(f"    {{ const int k = T_GOFF[{m * 16} + {pp}];\n"
                      f"      if (k >= 0) sP[(g + {8 * rw}) * 81 + k] = P{m}{pt}[{c}]"
                      + (f" + __ldg(ct + (long){nn} * 16 + {pp})" if m == 0 else "") + "; }\n")
        w("    __syncwarp();\n"
          "    #pragma unroll 1\n    for (int r = 0; r < 16; ++r) {\n"
          "      const int eo = __shfl_sync(F, oL, r);\n"
          "      if (eo >= 0) { float* dst = ddinv + (long)eo * 81;\n"
          "        dst[lane] = sP[r * 81 + lane]; dst[lane + 32] = sP[r * 81 + lane + 32]; if (lane < 17) dst[lane + 64] = sP[r * 81 + lane + 64]; }\n"
          "    }\n  }\n")
    for m in range(3 if not (DDS and CPR) else 0):
        for pt in range(2):
            for c in range(4):
                rw = c >> 1
                pp = f"{pt * 8} + 2 * t + {c & 1}"
                eo, nn = ("og8", "tg8") if rw else ("og", "tg")
                w(f"  {{ const int k = T_GOFF[{m * 16} + {pp}];\n"
                  f"    if (k >= 0 && {eo} >= 0" + (f" && P{m}{pt}[{c}] == 1.2345f" if ABL & 32 else "") + f") ddinv[(long){eo} * 81 + k] = P{m}{pt}[{c}]"
                  + (f" + __ldg(ct + (long){nn} * 16 + {pp})" if m == 0 else "") + "; }\n")
    if ZOFF:
        w("  #pragma unroll\n  for (int it = 0; it < 23; ++it) {\n"
          "    const int item = it * 32 + lane, r = item / 46, kz = item - r * 46;\n"
          "    const int eo = __shfl_sync(F, oL, r);\n"
          "    if (eo >= 0) ddinv[(long)eo * 81 + T_ZOFF[kz]] = 0.f;\n  }\n")
    w("}\n\n")
    w('extern "C" void s1m_launch(const __half* sz, const __half* sg, const float* dinv, const int* tgt, const int* orig,\n'
      '    const __half* wt, const float* ct, __half* dh, float* ddinv, int Ep, int N, const int* cnt, void* stream) {\n'
      '  static bool init = false; const int smem = ' + str(SMPAD + (90112 if CPA else ((BUFB * (CPR + 1) + (5184 if DDS == 1 else 0)) * BT // 32 if CPR else 0))) + ';\n'
      '  if (!init) { cudaFuncSetAttribute(s1m, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }\n'
      f'  s1m<<<(Ep + {BT // 2 - 1}) / {BT // 2}, {BT}, smem, (cudaStream_t)stream>>>(sz, sg, dinv, tgt, orig, wt, ct, dh, ddinv, Ep, N, cnt);\n}}\n')
    src = "".join(o)
    if GW:
        s1sm = SMPAD + ((BUFB * (CPR + 1) + (5184 if DDS == 1 else 0)) * BT // 32 if CPR else 0)
        assert not CPA
        helpers = (
            "__device__ const char* g_W; __device__ char* g_da;\n"
            "extern \"C\" void s1m_gset(const void* W, void* da) { cudaMemcpyToSymbol(g_W, &W, 8); cudaMemcpyToSymbol(g_da, &da, 8); }\n"
            "__device__ __forceinline__ void gwait(unsigned bar, unsigned ph) {\n"
            "  asm volatile(\"{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }\" :: \"r\"(bar), \"r\"(ph) : \"memory\"); }\n"
            "__device__ __forceinline__ void gissue(unsigned dst, const char* src, unsigned bar) {\n"
            "  asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;\" :: \"r\"(bar) : \"memory\");\n"
            "  asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 16384, [%2];\" :: \"r\"(dst), \"l\"(src), \"r\"(bar) : \"memory\"); }\n")
        src = src.replace("#include <cstdint>\n", "#include <cstdint>\n" + helpers, 1)
        gcode = (
            f"  if (threadIdx.x >= {BT}) {{\n"
            + (f"    extern __shared__ __align__(128) unsigned char gsm[];\n"
               f"    const unsigned ring = (unsigned)__cvta_generic_to_shared(gsm + {s1sm}), bar = ring + {GNST} * 16384;\n"
               f"    const int gt = threadIdx.x - {BT};\n"
               f"    const char* Wsrc = g_W + (blockIdx.x & 1) * 1146880L;\n"
               f"    char* dab = g_da + (long)blockIdx.x * 294912L;\n"
               f"    if (gt == 0) {{ for (int st = 0; st < {GNST}; ++st) asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\" :: \"r\"(bar + 8 * st)); asm volatile(\"fence.mbarrier_init.release.cluster;\"); asm volatile(\"fence.proxy.async.shared::cta;\"); }}\n"
               f"    asm volatile(\"bar.sync 1, {GW * 32};\");\n"
               f"    if (gt == 0) for (int st = 0; st < {GNST}; ++st) gissue(ring + st * 16384, Wsrc + st * 16384L, bar + 8 * st);\n"
               f"    for (int i = 0; i < 70; ++i) {{\n"
               f"      const int st = i % {GNST};\n"
               f"      gwait(bar + 8 * st, (i / {GNST}) & 1);\n"
               f"      for (int j = gt; j < 263; j += {GW * 32}) {{ const long o = (long)i * 4208 + j * 16; if (o + 16 <= 294912) __stcs(reinterpret_cast<uint4*>(dab + o), make_uint4(i, j, 0, 0)); }}\n"
               f"      asm volatile(\"bar.sync 1, {GW * 32};\");\n"
               f"      if (gt == 0 && i + {GNST} < 70) gissue(ring + st * 16384, Wsrc + (i + {GNST}) * 16384L, bar + 8 * st);\n"
               f"    }}\n" if GMODE & 2 else "")
            + "    return;\n  }\n"
            + ("" if GMODE & 1 else "  return;\n"))
        key = "  const long e0 = (long)blockIdx.x"
        assert key in src
        src = src.replace(key, gcode + key, 1)
        old_l = f"s1m<<<(Ep + {BT // 2 - 1}) / {BT // 2}, {BT}, smem,"
        assert old_l in src
        src = src.replace(old_l, f"s1m<<<(Ep + {BT // 2 - 1}) / {BT // 2}, {BT + 32 * GW}, smem + {GNST * 16384 + 64},")
        src = src.replace("cudaFuncAttributeMaxDynamicSharedMemorySize, smem)", f"cudaFuncAttributeMaxDynamicSharedMemorySize, smem + {GNST * 16384 + 64})")
    return src


_LIBS = {}


def _lib(dhp=None):
    """dhp: build the permuted-dh variant (S1M_DHP); None -> from env (1 only if S1M_DHP=1)"""
    global DHP, CPR, BUFB
    if dhp is None:
        dhp = DHP_ENV == "1"
    dhp = bool(dhp)
    if dhp not in _LIBS:
        old = (DHP, CPR, BUFB)
        DHP = int(dhp)
        CPR = int(CPR_ENV) if CPR_ENV is not None else (2 if dhp else 0)   # s1b: 2 rows ahead (was 1)
        BUFB = 2048 if (CPR and CPW16 and CPW2) else 1536
        try:
            src = _gen()
        finally:
            DHP, CPR, BUFB = old
        hsh = hashlib.sha1(src.encode()).hexdigest()[:12]
        d = os.path.join(tempfile.gettempdir(), f"uma_split_s1_mma_{os.getuid()}")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, f"s1m_{hsh}.so")
        if not os.path.exists(so):
            cu = os.path.join(d, f"s1m_{hsh}.cu")
            with open(cu, "w") as f:
                f.write(src)
            conda = os.environ.get("CONDA_PREFIX", "")
            inc = ["-I" + os.path.join(conda, "targets", "sbsa-linux", "include")] if conda else []
            subprocess.check_call(["nvcc", "-O3", "-std=c++17", "-gencode=arch=compute_100a,code=sm_100a", "-shared",
                                   "-Xcompiler", "-fPIC", "-Xptxas", "-v", *inc, "-o", so + ".tmp", cu],
                                  stdout=subprocess.DEVNULL, stderr=open(cu + ".log", "w"))
            try:
                sass = subprocess.run(["cuobjdump", "-sass", so + ".tmp"], capture_output=True, text=True).stdout
            except OSError:          # no cuobjdump on PATH: skip the check
                sass = ""
            import re as _re
            bad = [l for l in sass.splitlines() if "LDGSTS" in l and _re.search(r"\+UR\d+", l.split(",")[0]) and _re.search(r"desc\[UR\d*[13579]\]", l)]
            if bad:
                raise RuntimeError(f"s1_mma build {so}: ptxas emitted LDGSTS with a uniform smem base + odd desc UR "
                                   f"(illegal instruction at run time, see NOTES_S1B.md): {bad[0].strip()}")
            os.replace(so + ".tmp", so)
        lib = ctypes.CDLL(so)
        lib.s1m_launch.restype = None
        lib.dds = bool(DDS and (int(CPR_ENV) if CPR_ENV is not None else int(dhp)))
        _LIBS[dhp] = lib
    return _LIBS[dhp]


def use_dh_perm(s1w):
    """True if s1_mma(s1w, ...) writes dh in the permuted column order (S2 must use dh_perm_weights)"""
    return DHP_ENV == "1" or (DHP_ENV == "auto" and getattr(s1w, "dh_perm", False))


def _s0_wt_lb_pad(s1w, dOut):
    """split_s1.s0_wt_lb with a zeroed 1024-element tail (padding pairs of the mma B tiles point there)"""
    N = dOut.shape[0]
    C = s1w.C
    dev = dOut.device
    if not hasattr(s1w, "vcat"):
        s0_wt_lb(s1w, dOut[:1])
    Wt = torch.empty(N * 14208 + 1024, device=dev, dtype=torch.float16)
    Wt[N * 14208:].zero_()
    for lb, (lo, hi) in BLK.items():
        nb = hi - lo
        a = dOut[:, lo:hi].to(torch.float16, memory_format=torch.contiguous_format).view(N * nb, C)
        st = N * LB_START[lb]
        torch.mm(a, s1w.vcat[lb], out=Wt[st: st + N * nb * LB_SUMK[lb]].view(N * nb, LB_SUMK[lb]))
    ct = torch.mm(dOut.reshape(N, 9 * C).float(), s1w.c0m)
    return Wt, ct


S0P = int(os.environ.get("S1M_S0P", "1"))      # s1b: one Triton kernel converts dOut to the l-blocked FP16 GEMM operand + ct (fp32 dot)

_S0P_KERN = []


def _s0p_kernel():
    if not _S0P_KERN:
        import triton
        import triton.language as tl

        @triton.jit
        def s0p(d_ptr, c0_ptr, a_ptr, ct_ptr, N, C: tl.constexpr):
            n = tl.program_id(0)
            i = tl.arange(0, 16)
            c = tl.arange(0, C)
            msk = (i < 9)[:, None]
            x = tl.load(d_ptr + n.to(tl.int64) * (9 * C) + i[:, None] * C + c[None, :], mask=msk, other=0.0)
            w = tl.load(c0_ptr + i[:, None] * C + c[None, :], mask=msk, other=0.0)
            ct = tl.sum(x * w, axis=1)
            tl.store(ct_ptr + n.to(tl.int64) * 16 + i, ct)
            n64 = n.to(tl.int64)
            row = tl.where(i < 1, n64, tl.where(i < 4, N + n64 * 3 + (i - 1), 4 * N + n64 * 5 + (i - 4)))
            tl.store(a_ptr + row[:, None] * C + c[None, :], x.to(tl.float16), mask=msk)
        _S0P_KERN.append(s0p)
    return _S0P_KERN[0]


def _s0_wt_lb_pad_p(s1w, dOut):
    """_s0_wt_lb_pad with one Triton prep kernel (FP16 l-blocked dOut + ct) instead of 3 copies + an fp32 SIMT GEMM"""
    N = dOut.shape[0]
    C = s1w.C
    dev = dOut.device
    if not hasattr(s1w, "vcat"):
        s0_wt_lb(s1w, dOut[:1])
    if not hasattr(s1w, "c0rows"):
        c0m = s1w.c0m
        assert all(i == p for p, (i, _) in enumerate(PAIRS[0])) and len(PAIRS[0]) == 9
        c0r = torch.stack([c0m[i * C:(i + 1) * C, i] for i in range(9)]).contiguous()
        chk = torch.zeros_like(c0m)
        for i in range(9):
            chk[i * C:(i + 1) * C, i] = c0r[i]
        assert torch.equal(chk, c0m)
        s1w.c0rows = c0r
    d = dOut.contiguous()
    a = torch.empty(N * 9 * C, device=dev, dtype=torch.float16)
    ct = torch.empty(N, 16, device=dev, dtype=torch.float32)
    _s0p_kernel()[(N,)](d, s1w.c0rows, a, ct, N, C=C, num_warps=4)
    Wt = torch.empty(N * 14208 + 1024, device=dev, dtype=torch.float16)
    Wt[N * 14208:].zero_()
    for lb, (lo, hi) in BLK.items():
        nb = hi - lo
        st = N * LB_START[lb]
        torch.mm(a[N * lo * C: N * hi * C].view(N * nb, C), s1w.vcat[lb], out=Wt[st: st + N * nb * LB_SUMK[lb]].view(N * nb, LB_SUMK[lb]))
    return Wt, ct


def s1_mma(s1w, sz, sg, dinv, tgt, dOut, orig, E, cnt=None):
    """-> dh [Ep, 1408] FP16 row-major, dDinv [E, 81] fp32 (orig order, off-block zero). Same as split_s1_cu.s1_cu."""
    lib = _lib(use_dh_perm(s1w))
    dev = dOut.device
    Ep = tgt.numel()
    Wt, ct = (_s0_wt_lb_pad_p if S0P else _s0_wt_lb_pad)(s1w, dOut)
    dh = torch.empty(Ep, 1408, device=dev, dtype=torch.float16)
    ddinv = (torch.empty if (ZOFF or (DDS and getattr(lib, "dds", False))) else torch.zeros)(E, 81, device=dev, dtype=torch.float32)
    ts = [sz, sg, dinv, tgt, orig, Wt, ct, dh, ddinv]
    for t in ts:
        assert t.is_contiguous()
    lib.s1m_launch(*[ctypes.c_void_p(t.data_ptr()) for t in ts], ctypes.c_int(Ep), ctypes.c_int(dOut.shape[0]),
                   ctypes.c_void_p(cnt.data_ptr() if cnt is not None else None),
                   ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return dh, ddinv


def dh_perm_index(ncols=1408):
    """S1M_DHP=1: stored dh column p holds logical column dh_perm_index()[p] -> S2 must use W[idx] (rows permuted)"""
    idx = []
    for b in range(ncols // 16):
        for t in range(4):
            idx += [16 * b + 2 * t, 16 * b + 2 * t + 1, 16 * b + 8 + 2 * t, 16 * b + 9 + 2 * t]
    return idx


def dh_perm_weights(W16):
    """S1M_DHP=1 wiring: S2's three FP16 weights [640|512|256 rows, n] with rows permuted to the stored dh column order
    (use in place of blk.W16 in the S2 torch.mm calls; dh[:, :640] / [640:1152] / [1152:] slices unchanged)"""
    idx = torch.tensor(dh_perm_index(), device=W16[0].device)
    return [W16[0][idx[:640]].contiguous(), W16[1][idx[640:1152] - 640].contiguous(), W16[2][idx[1152:] - 1152].contiguous()]
