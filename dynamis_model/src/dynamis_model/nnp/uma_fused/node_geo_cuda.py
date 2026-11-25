"""Round-2 node / geometry backward (S3) as a raw CUDA kernel (torch load_inline; prototype --
port to CuTe DSL for production). One WARP per (node, side); lane = 4 channels; x[n] and the
dx accumulator live in registers; per edge (fixed CSR order):

    D (35 block-diag entries) loaded one per lane, broadcast by shuffles
    per M-row R (order 0,1,2,3,5,4,6,7,8 so rows sharing a radial row are adjacent):
        y = sum_j D[L,j] x_j ; dy = da * r ; dradial[q] (+)= da * y -> float4 stores
        partial dD[L,j] = sum over the lane's 4 channels dy * x_j ; dx_j += D[L,j] dy
    dD: warp reduce-scatter of the 32 first partials (31 shuffles) + butterfly for the last 3
    -> lane p writes dD pair p (tgt pass stores, src pass adds: deterministic, no atomics).
"""
import os

import torch

_SRC = r"""
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ float4 ld_h4(const __half* p) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    __half2 a = *reinterpret_cast<__half2*>(&u.x), b = *reinterpret_cast<__half2*>(&u.y);
    float2 fa = __half22float2(a), fb = __half22float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

template <int SIDE, bool FIRST, int R_L>
__global__ void __launch_bounds__(128) node_geo_kernel(
        const float* __restrict__ x, const float* __restrict__ d,
        const __half* __restrict__ da0, const __half* __restrict__ da1, const __half* __restrict__ da2,
        const __half* __restrict__ rad, const int* __restrict__ orig,
        const int* __restrict__ ptr, const int* __restrict__ eidx,
        float* __restrict__ dx, float* __restrict__ drad, float* __restrict__ dD, int N) {
    constexpr int ORDER[9] = {0, 1, 2, 3, 5, 4, 6, 7, 8};      // M-rows, radial-row pairs adjacent
    constexpr int MP[9] = {0, 2, 6, 3, 7, 1, 5, 8, 4};         // M-row -> L
    constexpr int RR[9] = {0, 1, 2, 3, 4, 3, 4, 5, 5};         // M-row -> radial row
    constexpr int LBK[9] = {0, 1, 1, 1, 2, 2, 2, 2, 2};
    constexpr int LO[3] = {0, 1, 4}, NB[3] = {1, 3, 5}, PB[3] = {0, 1, 10};
    const int lane = threadIdx.x & 31;
    const long n = (long)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    const int c = lane * 4;
    // pair p -> offset L*9+j (lanes own pair lane and, for lanes 0..2, pair 32+lane)
    int offA = 0, offB = 0;
    {
        int p = 0;
#pragma unroll
        for (int L = 0; L < 9; ++L) {
#pragma unroll
            for (int j = LO[LBK[L]]; j < LO[LBK[L]] + NB[LBK[L]]; ++j) {
                if (p == lane) offA = L * 9 + j;
                if (p == lane + 32) offB = L * 9 + j;
                ++p;
            }
        }
    }
    float4 xr[9], dxr[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        xr[j] = *reinterpret_cast<const float4*>(x + n * 1152 + j * 128 + c);
        dxr[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int start = ptr[n], end = ptr[n + 1];
    for (int k = start; k < end; ++k) {
        const long e = eidx[k];
        const long eo = orig[e];
        const float dA = d[e * 81 + offA];
        const float dB = lane < 3 ? d[e * 81 + offB] : 0.f;
        float part[35];
        float4 dracc = make_float4(0.f, 0.f, 0.f, 0.f);
        long rbase;
        if (R_L == 1) rbase = (e >> 7) * (128 * 1536) + (e & 127) * 8;
        else rbase = e * 1536;
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int R = ORDER[t];
            const int L = MP[R], q = RR[R], lb = LBK[L], lo = LO[lb], nb = NB[lb];
            const int pb = PB[lb] + (L - lo) * nb;
            const __half* dap = R < 3 ? da0 + e * 768 + R * 256 : (R < 7 ? da1 + e * 1024 + (R - 3) * 256
                                                                         : da2 + e * 512 + (R - 7) * 256);
            const float4 a = ld_h4(dap + SIDE * 128 + c);
            const int col = q * 256 + SIDE * 128 + c;
            const float4 r = R_L == 1 ? ld_h4(rad + rbase + (col >> 3) * 1024 + (col & 7)) : ld_h4(rad + rbase + col);
            float Dv[5];
            float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int jj = 0; jj < nb; ++jj) {
                const int P = pb + jj;
                Dv[jj] = P < 32 ? __shfl_sync(0xffffffffu, dA, P) : __shfl_sync(0xffffffffu, dB, P - 32);
                const float4 xv = xr[lo + jj];
                y.x += Dv[jj] * xv.x; y.y += Dv[jj] * xv.y; y.z += Dv[jj] * xv.z; y.w += Dv[jj] * xv.w;
            }
            const float4 dy = make_float4(a.x * r.x, a.y * r.y, a.z * r.z, a.w * r.w);
            dracc.x += a.x * y.x; dracc.y += a.y * y.y; dracc.z += a.z * y.z; dracc.w += a.w * y.w;
            const bool last = (t == 8) || (RR[ORDER[t + 1 < 9 ? t + 1 : 8]] != q);
            if (last) {
                *reinterpret_cast<float4*>(drad + eo * 1536 + q * 256 + SIDE * 128 + c) = dracc;
                dracc = make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (int jj = 0; jj < nb; ++jj) {
                const float4 xv = xr[lo + jj];
                part[pb + jj] = dy.x * xv.x + dy.y * xv.y + dy.z * xv.z + dy.w * xv.w;
                float4& g = dxr[lo + jj];
                g.x += Dv[jj] * dy.x; g.y += Dv[jj] * dy.y; g.z += Dv[jj] * dy.z; g.w += Dv[jj] * dy.w;
            }
        }
        // reduce-scatter part[0..31] over the warp: lane ends with the full sum of pair `lane`
#pragma unroll
        for (int h = 16; h >= 1; h >>= 1) {
            const bool up = (lane & h) != 0;
#pragma unroll
            for (int i = 0; i < h; ++i) {
                const float send = up ? part[i] : part[i + h];
                const float keep = up ? part[i + h] : part[i];
                part[i] = keep + __shfl_xor_sync(0xffffffffu, send, h);
            }
        }
        float vB = 0.f;
#pragma unroll
        for (int i = 32; i < 35; ++i) {
            float v = part[i];
#pragma unroll
            for (int h = 16; h >= 1; h >>= 1) v += __shfl_xor_sync(0xffffffffu, v, h);
            if (lane == i - 32) vB = v;
        }
        float* o = dD + eo * 81;
        if (FIRST) {
            o[offA] = part[0];
            if (lane < 3) o[offB] = vB;
        } else {
            o[offA] += part[0];
            if (lane < 3) o[offB] += vB;
        }
    }
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        float4* p = reinterpret_cast<float4*>(dx + n * 1152 + j * 128 + c);
        if (FIRST) *p = dxr[j];
        else { float4 v = *p; v.x += dxr[j].x; v.y += dxr[j].y; v.z += dxr[j].z; v.w += dxr[j].w; *p = v; }
    }
}

template <int SIDE, bool FIRST, int R_L>
void launch(torch::Tensor x, torch::Tensor d, torch::Tensor da0, torch::Tensor da1, torch::Tensor da2,
            torch::Tensor rad, torch::Tensor orig, torch::Tensor ptr, torch::Tensor eidx,
            torch::Tensor dx, torch::Tensor drad, torch::Tensor dD) {
    const int N = x.size(0);
    node_geo_kernel<SIDE, FIRST, R_L><<<(N + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), d.data_ptr<float>(),
        (const __half*)da0.data_ptr<at::Half>(), (const __half*)da1.data_ptr<at::Half>(), (const __half*)da2.data_ptr<at::Half>(),
        (const __half*)rad.data_ptr<at::Half>(), orig.data_ptr<int>(), ptr.data_ptr<int>(), eidx.data_ptr<int>(),
        dx.data_ptr<float>(), drad.data_ptr<float>(), dD.data_ptr<float>(), N);
}

void node_geo(torch::Tensor x, torch::Tensor d, torch::Tensor da0, torch::Tensor da1, torch::Tensor da2,
              torch::Tensor rad, torch::Tensor orig, torch::Tensor ptr0, torch::Tensor eidx0,
              torch::Tensor ptr1, torch::Tensor eidx1, torch::Tensor dx, torch::Tensor drad, torch::Tensor dD,
              int64_t r_layout) {
    if (r_layout == 1) {
        launch<1, true, 1>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD);
        launch<0, false, 1>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD);
    } else {
        launch<1, true, 0>(x, d, da0, da1, da2, rad, orig, ptr1, eidx1, dx, drad, dD);
        launch<0, false, 0>(x, d, da0, da1, da2, rad, orig, ptr0, eidx0, dx, drad, dD);
    }
}
"""

_CPP = "void node_geo(torch::Tensor x, torch::Tensor d, torch::Tensor da0, torch::Tensor da1, torch::Tensor da2, " \
       "torch::Tensor rad, torch::Tensor orig, torch::Tensor ptr0, torch::Tensor eidx0, torch::Tensor ptr1, " \
       "torch::Tensor eidx1, torch::Tensor dx, torch::Tensor drad, torch::Tensor dD, int64_t r_layout);"

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0a")
        conda = os.environ.get("CONDA_PREFIX", "")
        inc = [os.path.join(conda, "targets", "sbsa-linux", "include")] if conda else []
        _EXT = load_inline("uma_node_geo_cuda", cpp_sources=_CPP, cuda_sources=_SRC, functions=["node_geo"],
                           extra_cuda_cflags=["-O3", "-lineinfo"], extra_include_paths=inc,
                           verbose=False)
    return _EXT


def node_geo_cuda(x, d, da, radial, csr, orig, num_out, r_layout):
    """same contract as node_geo2.node_geo2 (da = (da0, da1, da2) row-major FP16)"""
    ext = _ext()
    dev = x.device
    N = x.shape[0]
    dx = torch.empty(N, 9, 128, device=dev, dtype=torch.float32)
    drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    dD = torch.zeros(num_out, 81, device=dev, dtype=torch.float32)
    ext.node_geo(x, d, *da, radial, orig, *csr, dx, drad, dD, r_layout)
    return dx, dD, drad
