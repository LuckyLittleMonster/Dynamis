import sys, torch
sys.path.insert(0, "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study")
from mtslib import *
s = System(); u = UMA(s)
x = s.x0.clone()
for sign in (-1, +1):
    Es = []
    for sh in (0.0, 1.7, 5.3, 11.1):
        xs = x + sh; xw = xs - torch.floor(xs / s.L) * s.L
        ei, off = u.graph(xw)       # off = -co
        E, F = u._predict(xw.float(), ei, (-sign) * off)   # sign=+1 -> +co
        Es.append(E)
    print(f"offsets {'+co' if sign > 0 else '-co'}: E under rigid translations {['%.4f' % e for e in Es]}")
