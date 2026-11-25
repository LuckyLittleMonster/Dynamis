"""micro-benchmark: dynamis::pos_diff backward vs inductor's atomic version, gate patch (16k sizes). NOTES_DET.md"""
import torch
from dynamis_model.nnp.det_ops import pos_diff
N, E = 16002, 557738
torch.manual_seed(0)
pos = torch.randn(N, 3, device="cuda", requires_grad=True)
src = torch.randint(0, N, (E,), device="cuda"); tgt = torch.sort(torch.randint(0, N, (E,), device="cuda"))[0]
g = torch.randn(E, 3, device="cuda")
fa = torch.compile(lambda p: (pos_diff(p, src, tgt) * g).sum())
fb = torch.compile(lambda p: ((p[src] - p[tgt]) * g).sum())


def t(f, n=50):
    for _ in range(5):
        torch.autograd.grad(f(pos), pos)
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize(); s.record()
    for _ in range(n):
        torch.autograd.grad(f(pos), pos)
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n
print(f"fwd+bwd ms: pos_diff {t(fa):.3f}  plain indexing (atomics) {t(fb):.3f}")
