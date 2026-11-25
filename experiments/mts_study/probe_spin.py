import sys, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
s = System(); u = UMA(s)
x = s.x0.clone(); v = s.maxwell(298.0, 1)
E, F = u.full(x); print("spin", u.spin, "E", E, "Frms", F.pow(2).mean().sqrt().item())
rec = respa(s, u.full, None, x, v, 0.5, 1, 400, log=True)
x = rec["x"]; d = s.mic(x[:, None] - x[None]).norm(dim=-1); d[s.mol[:, None] == s.mol[None]] = 1e9
dch, doo = s.bond_lengths(x)
print("spin", u.spin, "min intermol", d.min().item(), "max CH", dch.max().item(), "max OO", doo.max().item())
