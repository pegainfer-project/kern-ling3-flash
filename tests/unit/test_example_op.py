"""Level 0 operator unit test template.

Verify each custom CUDA / Triton / CuTe DSL kernel directly against its
mathematical formula in FP32/FP64 (no external inference engine required).
Also run under `compute-sanitizer --tool memcheck` during bringup.
"""

import pytest


@pytest.mark.skip(reason="Template placeholder: replace with model operator unit tests during bringup")
def test_example_rms_norm_math():
    """Compare compiled cubin output against pure FP32 RMSNorm formula."""
    pass
