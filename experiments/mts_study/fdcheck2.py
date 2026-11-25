import sys, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
s = System(); u = UMA(s)
x = s.x0.clone()
E1, F1 = u.full(x); E2, F2 = u.full(x)
print("repeat:", E1 - E2, (F1 - F2).abs().max().item())
ei, off = u.graph(x)
ei2, off2 = u.graph(x + 1e-6)
print("graph edges", ei.shape, ei2.shape, "same set:", torch.equal(ei, ei2))
g = torch.Generator(device=dev).manual_seed(0)
d = torch.randn(x.shape, generator=g, device=dev, dtype=torch.float64); d /= d.norm()
E0, F0 = u._predict(x.float(), ei, off)
for h in (1e-2, 1e-3, 1e-4):
    Ep, _ = u._predict((x + h * d).float(), ei, off); Em, _ = u._predict((x - h * d).float(), ei, off)
    print(f"fixed graph h {h}: FD {(Ep - Em) / (2 * h):.5f}  -F.d {-(F0 * d).sum().item():.5f}")
# distances of edges in graph: check cutoff & offsets sign
vec = x[ei[1]] - x[ei[0]] + off.double() @ s.cell[0].double()
vec2 = x[ei[0]] - x[ei[1]] + off.double() @ s.cell[0].double()
print("edge lengths conv1 max", vec.norm(dim=-1).max().item(), "conv2 max", vec2.norm(dim=-1).max().item())
