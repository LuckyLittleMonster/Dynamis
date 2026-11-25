"""How many SMs are really usable? Launch many CTAs that spin ~50 us and record %smid; also time
persistent-style grids of 144..160 equal CTAs (a 2nd wave shows as a ~2x step).
    python benchmarks/uma_fused/probe_smid.py"""
import torch, triton, triton.language as tl

@triton.jit
def k(out_ptr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    smid = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    x = pid.to(tl.float32)
    for i in range(ITERS):
        x = x * 1.0000001 + 0.5
    tl.store(out_ptr + pid * 2, smid)
    tl.store(out_ptr + pid * 2 + 1, x.to(tl.int32))

p = torch.cuda.get_device_properties(0)
print("torch multi_processor_count", p.multi_processor_count)
o = torch.zeros(2 * 4096, dtype=torch.int32, device="cuda")
k[(4096,)](o, ITERS=20000, num_warps=1); torch.cuda.synchronize()
sm = o[0::2].cpu()
print("distinct smid", sm.unique().numel(), "max smid + 1", int(sm.max()) + 1)
for n in (144, 148, 150, 152, 153, 156, 160, 296, 304):
    o2 = torch.zeros(2 * n, dtype=torch.int32, device="cuda")
    fn = lambda: k[(n,)](o2, ITERS=200000, num_warps=4)
    fn(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); fn(); fn(); fn(); e.record(); torch.cuda.synchronize()
    print(f"grid {n}: {s.elapsed_time(e) / 3:.3f} ms, distinct smid {o2[0::2].unique().numel()}")
