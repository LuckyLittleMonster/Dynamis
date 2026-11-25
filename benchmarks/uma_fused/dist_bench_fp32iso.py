"""fp32ref agent: dist_bench_fp32 (TF32 off) + the Dynamis fused path ALSO with TF32 off.
dynamis_fused.fused_inference_settings forces tf32=True (the fused path is validated in TF32 mode); this wrapper
keeps tf32=False so that the fused edge block (FP16 operands, own kernels) and the FP16_PARTS groups are the only
reduced-precision parts -> isolation of their error vs the FP32 reference. Measurement only, no library edit."""
import dataclasses
import os
import runpy
import sys

import dynamis_model.nnp.uma_fused.dynamis_fused as DF

_orig = DF.fused_inference_settings
DF.fused_inference_settings = lambda s: dataclasses.replace(_orig(s), tf32=False)
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist_bench_fp32.py")
runpy.run_path(sys.argv[0], run_name="__main__")
