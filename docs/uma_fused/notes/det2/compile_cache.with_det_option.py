"""Persistent torch.compile / inductor cache for Dynamis (NOTES_HEADCACHE.md).

Why: torch.compile'd models (UMA turbo / fused path) contain Triton reductions with several candidate configs
(XBLOCK / R0_BLOCK / num_warps). Inductor picks one by TIMING it on the first launch and stores the pick as a
``<hash>.best_config`` file in its cache directory. Different configs = different summation order = different
rounding: two processes that autotune independently (empty / node-local cache, default ``/tmp/torchinductor_<user>``)
differ by ~5-6e-4 relative in the forces (12-38 kernels pick differently). Processes that READ the same cached
choices are bitwise identical. So the cache must be persistent and shared.

What lives in the cache directory (all keyed by content hashes, safe to share between concurrent processes):
  * ``<2 chars>/<hash>.best_config``  autotune choice per Triton kernel                 <- decides the bits
  * ``fxgraph/``                     FX graph cache: compiled output code, WITH its Triton kernels already narrowed
                                     to the autotuned config (torch 2.13 bundles them)   <- decides the bits
  * ``aotautograd/``                 AOTAutograd cache (joint fwd/bwd graphs, refer to fxgraph entries)
  * ``triton/<device>/``             compiled Triton binaries (time only; unless TRITON_CACHE_DIR is set)
  * ``<2 chars>/<hash>.py``          generated kernel sources (time only)
A second effect: graphs compiled for different system sizes share one FX key (dynamic shapes, they differ only in
shape guards) but not their code -> ``set_size_tag`` (below) gives every node count its own entries.
Keying: the best_config file name hashes the kernel source (which embeds size hints and the device properties:
compute capability, SM count, ...) plus torch's own source hash (``torch_key``), and its content carries the hash of
the candidate list, so a torch / triton upgrade or a different GPU model simply misses (re-autotunes and adds
entries) instead of reusing a stale choice.

Directory, in this order:
  1. ``TORCHINDUCTOR_CACHE_DIR`` if already set (user / site setting wins, used as is) -- except when it equals
     torch's own default ``/tmp/torchinductor_<user>`` (inductor exports that on first use, e.g. while fairchem is
     imported), which counts as unset;
  2. ``DYNAMIS_COMPILE_CACHE_DIR``;
  3. default ``$XDG_CACHE_HOME/dynamis/inductor`` (``~/.cache/dynamis/inductor``): persistent across jobs / nodes
     that share the home file system (unlike /tmp).
``DYNAMIS_COMPILE_CACHE=0`` leaves torch's defaults untouched (node-local /tmp cache: cross-process bits then depend
on which process autotuned first on that node).

Sharing across machines: point every machine at the same directory (shared FS) or copy the directory; entries only
apply to the same GPU model + torch/triton build (the keys above). An empty directory works (first compile is
slower: autotuning + compilation, ~1-2 min extra for UMA-s); it is populated by that first process and reused after.

Optional ``DYNAMIS_INDUCTOR_DETERMINISTIC=1`` -> ``torch._inductor.config.deterministic = True`` (torch >= 2.9).
Measured (NOTES_HEADCACHE): no speed cost, but NOT cache-independent for UMA-s at 2k (two cold processes still
differed), so it does not replace the shared cache; off by default.
"""
import os

_DONE = [None]


def default_cache_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "dynamis", "inductor")


def _torch_default_dir() -> str:
    try:
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir as tdd
        return os.path.abspath(tdd())
    except Exception:
        return ""


def _det_scale_rblock():
    """NOTES_DET2.md: deterministic variant of inductor's dynamic_scale_rblock (keep the occupancy-driven R0_BLOCK
    halving, drop the timing-based choice between the original and the halved kernels)."""
    try:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except ImportError:
        return
    f0 = CachingAutotuner._dynamic_scale_rblock
    if getattr(f0, "_dynamis_det", False):
        return

    def f(self):
        n0 = len(self.compile_results or [])
        f0(self)
        if len(self.compile_results or []) > n0 and len(self.launchers or []) > 1:
            self.launchers = [self.launchers[-1]]
            self.compile_results = [self.compile_results[-1]]
    f._dynamis_det = True
    CachingAutotuner._dynamic_scale_rblock = f


def configure_compile_cache() -> str | None:
    """Idempotent; call before the first torch.compile'd call (UMAModel.__init__ does). Returns the cache dir in use
    (None when DYNAMIS_COMPILE_CACHE=0)."""
    if _DONE[0] is not None:
        return _DONE[0] or None
    # NOTES_DET2.md: inductor's dynamic_scale_rblock compiles a halved-R0_BLOCK variant of every single-config looped
    # reduction whose register use limits occupancy and then picks between the variants by TIMING at the first launch
    # (not stored in the autotune cache): a per-process coin flip at 2k (e.g. the RMSNorm backward of edge block 3:
    # R0_BLOCK 1024 vs 512 -> different summation order -> forces 2.5e-4 apart, energy bitwise). Off by default
    # (inductor_meta is baked into the generated code and enters the FX-graph key -> one recompile);
    # DYNAMIS_INDUCTOR_SCALE_RBLOCK=1 restores torch's default.
    # DYNAMIS_INDUCTOR_SCALE_RBLOCK=det keeps the scaling but always takes the most-halved candidate (no timing).
    import torch._inductor.config as ic
    _rb = os.environ.get("DYNAMIS_INDUCTOR_SCALE_RBLOCK", "0")
    if _rb == "det":
        _det_scale_rblock()
    elif _rb != "1" and hasattr(ic, "dynamic_scale_rblock"):
        ic.dynamic_scale_rblock = False
    if os.environ.get("DYNAMIS_COMPILE_CACHE", "1") == "0":
        _DONE[0] = ""
        return None
    d = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if d and os.path.abspath(d) == _torch_default_dir():
        # inductor's cache_dir() writes its /tmp default INTO the environment on first use (importing fairchem does
        # that) -> indistinguishable from "not set": replace it
        d = None
    if not d:
        d = os.environ.get("DYNAMIS_COMPILE_CACHE_DIR") or default_cache_dir()
        d = os.path.abspath(os.path.expanduser(d))
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = d   # read by inductor's cache_dir() on every use
    os.makedirs(d, exist_ok=True)
    import torch._inductor.config as ic
    # the caches that make a fresh process reuse the stored choices / artifacts (all torch defaults, but a user / site
    # TORCHINDUCTOR_* setting may have turned them off; TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 still wins)
    ic.autotune_local_cache = True
    ic.fx_graph_cache = True
    try:
        import torch._functorch.config as fc
        fc.enable_autograd_cache = True
    except (ImportError, AttributeError):
        pass
    if os.environ.get("DYNAMIS_INDUCTOR_DETERMINISTIC", "0") == "1" and hasattr(ic, "deterministic"):
        ic.deterministic = True
    _DONE[0] = d
    return d


try:
    from torch._inductor.custom_graph_pass import CustomGraphPass as _CGP
except ImportError:   # old torch: no size keying
    _CGP = object


class _SizeKeyPass(_CGP):
    """No-op post-grad pass whose uuid() carries the node count: inductor puts custom-pass uuids into the FX-graph
    and AOTAutograd cache keys (NOT into the Triton autotune key, which must stay size-independent: entries are
    looked up from compile workers too). Wraps a pass the user may have installed."""

    def __init__(self, inner=None):
        self.inner = inner
        self.tag = ""

    def __call__(self, graph):
        if self.inner is not None:
            self.inner(graph)

    def uuid(self):
        inner = self.inner.uuid() if self.inner is not None and hasattr(self.inner, "uuid") else None
        return ("dynamis-size-key", self.tag, inner)


_SIZE_PASS = [None]


def set_size_tag(n_nodes: int) -> None:
    """Key the FX-graph / AOTAutograd cache entries by the node count the model is compiled for.

    The model is compiled with dynamic shapes, but inductor generates code (reduction configs, persistent vs looped
    reductions, ...) from the size HINTS of the first call; entries compiled for different sizes share one FX-graph
    cache key and differ only in their shape guards (e.g. N <= 1998 vs N <= 16002). A lookup returns the
    first entry (sorted by file name) whose guards pass, so after a 16k run had populated the cache, a fresh 2k
    process loaded the 16k-compiled graph (3.3e-4 force difference vs the 2k process that populated the cache;
    NOTES_HEADCACHE.md). With the node count in a no-op custom pass's uuid (part of both keys) every size gets its own
    entries. Only read when something compiles; rewritten only when N changes.
    NOT via torch.compiler.config.cache_key_tag: that also enters the autotune key and is not seen by inductor's
    compile workers -> every process missed its own autotune entries and re-autotuned (measured, NOTES_HEADCACHE).
    DYNAMIS_COMPILE_CACHE_SIZE_TAG=0 disables it."""
    if _DONE[0] in (None, "") or _CGP is object or os.environ.get("DYNAMIS_COMPILE_CACHE_SIZE_TAG", "1") == "0":
        return
    import torch._inductor.config as ic
    p = _SIZE_PASS[0]
    if p is None or ic.post_grad_custom_pre_pass is not p:
        p = _SIZE_PASS[0] = _SizeKeyPass(ic.post_grad_custom_pre_pass)
        ic.post_grad_custom_pre_pass = p
    p.tag = f"n{int(n_nodes)}"
