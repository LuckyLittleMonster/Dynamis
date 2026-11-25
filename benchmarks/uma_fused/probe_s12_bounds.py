"""s12: S2 (da = dh . W, cuBLAS FP16) with dh HBM-cold (today) vs dh L2-hot (stride-0 batched A) vs write-only floor.
Bound for the S2 side of an S1+S2 fusion (dh never in HBM).   python benchmarks/uma_fused/probe_s12_bounds.py [--ep 619776]"""
import argparse
import torch


def timeit(f, n=20, rounds=5):
    ts = []
    for _ in range(rounds):
        f(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(n):
            f()
        b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / n)
    ts.sort()
    return ts[len(ts) // 2]


ap = argparse.ArgumentParser()
ap.add_argument("--ep", type=int, default=619776)
ap.add_argument("--chunk", type=int, default=8192)
args = ap.parse_args()
dev = "cuda"
Ep, CH = args.ep, args.chunk
B = Ep // CH
Ep = B * CH
torch.manual_seed(0)
dims = [(640, 768), (512, 1024), (256, 512)]
W = [torch.randn(k, n, device=dev).half() * 0.05 for k, n in dims]
dh = torch.randn(Ep, 1408, device=dev).half()
da = [torch.empty(Ep, n, device=dev, dtype=torch.float16) for _, n in dims]
offs = [0, 640, 1152]


def s2_cold():
    for i, (k, n) in enumerate(dims):
        torch.mm(dh[:, offs[i]:offs[i] + k], W[i], out=da[i])


dhc = dh[:CH].contiguous()
dhs = [dhc[:, offs[i]:offs[i] + k].unsqueeze(0).expand(B, CH, k) for i, (k, n) in enumerate(dims)]
Wb = [W[i].unsqueeze(0).expand(B, k, n) for i, (k, n) in enumerate(dims)]
dab = [d.view(B, CH, n) for d, (_, n) in zip(da, dims)]


def s2_hot():
    for i in range(3):
        torch.bmm(dhs[i], Wb[i], out=dab[i])


def fill():
    for d in da:
        d.fill_(1.0)


m0 = torch.cuda.memory_allocated()
s2_hot(); torch.cuda.synchronize()
print(f"Ep {Ep}  hot extra alloc {(torch.cuda.max_memory_allocated() - m0) / 1e9:.2f} GB (should be ~0: no copy of expanded A)")
ref = torch.mm(dhc[:, :640], W[0])
print("hot check", (dab[0][3] - ref).abs().max().item())
for name, f in (("S2 cold (dh from HBM)", s2_cold), ("S2 hot (dh L2-resident, stride-0 batch)", s2_hot),
                ("da write-only floor (fill 2.86 GB)", fill)):
    print(f"{name}: {timeit(f):.3f} ms", flush=True)
for i, (k, n) in enumerate(dims):
    fc = lambda i=i, k=k: torch.mm(dh[:, offs[i]:offs[i] + k], W[i], out=da[i])
    fh = lambda i=i: torch.bmm(dhs[i], Wb[i], out=dab[i])
    print(f"  m{i}: cold {timeit(fc):.3f}  hot {timeit(fh):.3f}", flush=True)
