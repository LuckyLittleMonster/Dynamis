import sys, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
s = System(); u = UMA(s)
x = s.x0.clone()
E, F = u.full(x)
g = torch.Generator(device=dev).manual_seed(0)
for h in (1e-2, 3e-3, 1e-3):
    d = torch.randn(x.shape, generator=g, device=dev, dtype=torch.float64); d /= d.norm()
    Ep, _ = u.full(x + h * d); Em, _ = u.full(x - h * d)
    print(f"h {h}: FD dE/dh {(Ep - Em) / (2 * h):.5f}  -F.d {-(F * d).sum().item():.5f}")
# single atom displacement
for i in (0, 1, 1500):
    for h in (1e-3,):
        d = torch.zeros_like(x); d[i, 0] = 1
        Ep, _ = u.full(x + h * d); Em, _ = u.full(x - h * d)
        print(f"atom {i} z={s.z[i].item()}: FD {(Ep - Em) / (2 * h):.4f}  -F {-F[i, 0].item():.4f}")
# mol model consistency
E, F = u.mol(x)
d = torch.randn(x.shape, generator=g, device=dev, dtype=torch.float64); d /= d.norm(); h = 3e-3
Ep, _ = u.mol(x + h * d); Em, _ = u.mol(x - h * d)
print(f"mol: FD {(Ep - Em) / (2 * h):.5f}  -F.d {-(F * d).sum().item():.5f}")
