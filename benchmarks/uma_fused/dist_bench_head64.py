"""fp32ref agent: dist_bench.py (TF32 mode, unchanged otherwise) with the energy head MLP (energy_block) evaluated in
FP64 -> isolates the TF32 error of the per-atom energy head from the rest. Measurement only, no library edit."""
import os
import runpy
import sys

import torch
from dynamis_model.nnp import UMAModel

_init = UMAModel.__init__


class _F64(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m   # no copy: MOLE layers are merged in place later (merge_mole on first predict)

    def forward(self, x):
        pb = {n: t.double() if t.is_floating_point() else t
              for n, t in list(self.m.named_parameters()) + list(self.m.named_buffers())}
        return torch.func.functional_call(self.m, pb, (x.double(),)).to(x.dtype)


def _patched(self, *a, **k):
    _init(self, *a, **k)
    h = self.main_model.output_heads["energyandforcehead"].head
    h = getattr(h, "original_head", h)
    h.energy_block = _F64(h.energy_block)
    print("head64: energy_block ->", h.energy_block, flush=True)


UMAModel.__init__ = _patched
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist_bench.py")
runpy.run_path(sys.argv[0], run_name="__main__")
