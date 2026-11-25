"""dynamis::pos_diff (NOTES_DET.md): forward bitwise == pos[src] - pos[tgt]; backward == the plain expression's
gradient up to fp32 summation order and bitwise reproducible call to call (eager and torch.compile)."""
import pytest
import torch

from dynamis_model.nnp.det_ops import pos_diff

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _data(N=2000, E=60000, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.randn(N, 3, generator=g).to(DEV).requires_grad_(True)
    src = torch.randint(0, N, (E,), generator=g).to(DEV)
    tgt = torch.sort(torch.randint(0, N, (E,), generator=g))[0].to(DEV)
    w = (torch.randn(E, 3, generator=g) * 100.0).to(DEV)   # large, cancelling per-edge gradients (as in UMA)
    return pos, src, tgt, w


@pytest.mark.parametrize("compiled", [False, True])
def test_pos_diff_matches_and_is_reproducible(compiled):
    pos, src, tgt, w = _data()
    f = lambda p: (pos_diff(p, src, tgt) * w).sum()   # noqa: E731
    if compiled:
        f = torch.compile(f, fullgraph=True)
    assert torch.equal(pos_diff(pos, src, tgt), pos[src] - pos[tgt])
    g_ref = torch.autograd.grad(((pos[src] - pos[tgt]) * w).sum(), pos)[0]
    grads = [torch.autograd.grad(f(pos), pos)[0] for _ in range(3)]
    torch.testing.assert_close(grads[0], g_ref, rtol=1e-5, atol=1e-3)
    assert all(torch.equal(grads[0], g) for g in grads[1:])
