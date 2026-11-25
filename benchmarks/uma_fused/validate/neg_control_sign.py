"""Negative control for dynamis_model/tests/test_uma_pbc_offsets.py (NOTES_VALIDATE.md): re-introduce the old
``-cell_offsets`` by wrapping radius_graph_pbc_cuda inside dynamis_model.nnp.uma (no library edit) and run the
translation-invariance test; it is EXPECTED to fail. Usage: python neg_control_sign.py [stock|fused]"""
import os
import sys

import pytest
import dynamis_model.nnp.uma as U

_orig = U.radius_graph_pbc_cuda


def _neg(*a, **k):
    ei, off, nn = _orig(*a, **k)
    return ei, -off, nn


U.radius_graph_pbc_cuda = _neg
test = os.path.join(os.path.dirname(__file__), "../../../dynamis_model/tests/test_uma_pbc_offsets.py")
sys.exit(pytest.main([test, "-s", "-x", "-k", "translation and " + (sys.argv[1] if len(sys.argv) > 1 else "stock"),
                      "-p", "no:cacheprovider"]))
