"""Small fused glue kernels around the fused edge block.

gather_half(src, idx, out, cnt=None): out[p, :] = fp16(src[idx[p], :]) in ONE pass (replaces
`src.half().index_select(0, idx)`: reads fp32 + writes fp16 + reads fp16 + writes fp16). Elementwise
round-to-nearest-even cast -> bitwise identical to the torch version. With `cnt` (capacity mode, device
tile count [1] int32) rows of padding tiles (>= cnt[0] * 128) are skipped.
gather_cast_f16(src, idx): allocating wrapper (eager path).

Merge note: agent A's `_gather_cast_kernel` (2-D grid, 4 rows x 512 cols per program) and agent B's
`_gather_half` did the same thing; B's is kept (16k, Ep_cap 712832 rows x 1536: 0.774 ms with counts /
0.820 ms all rows vs A's 0.850 ms; 2k: 0.112 / 0.118 vs 0.122 ms; identical bits).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gather_half(src_ptr, idx_ptr, out_ptr, cnt_ptr, C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
                 DYN: tl.constexpr):
    """out[p, :] = fp16(src[idx[p], :]).
    Capacity mode: rows of padding tiles (>= cnt[0] * 128) are skipped — no kernel reads them (K0 / K1 / K2 / S1
    stop at cnt, S3 reads real edges only); padding slots inside real tiles are gathered from edge 0 as before."""
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    if DYN:
        if pid * BR >= tl.load(cnt_ptr) * 128:
            return
    e = tl.load(idx_ptr + rows).to(tl.int64)
    for c0 in tl.static_range(0, C, BC):
        cols = c0 + tl.arange(0, BC)
        v = tl.load(src_ptr + e[:, None] * C + cols[None, :])
        tl.store(out_ptr + rows.to(tl.int64)[:, None] * C + cols[None, :], v.to(tl.float16))


def gather_half(src, idx, out, cnt=None):
    C = src.shape[1]
    BR = 16
    assert idx.numel() % BR == 0 and src.is_contiguous() and out.is_contiguous() and C % 512 == 0
    _gather_half[(idx.numel() // BR,)](src, idx, out, cnt if cnt is not None else idx, C=C, BR=BR, BC=512,
                                       DYN=cnt is not None, num_warps=4)
    return out


def gather_cast_f16(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    assert src.dim() == 2
    out = torch.empty(idx.numel(), src.shape[1], device=src.device, dtype=torch.float16)
    return gather_half(src.contiguous(), idx, out)
