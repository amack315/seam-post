"""Signed selections (cfg.pos_sel): tests/pos_sel_checks.py in a process
of its own per mode (the kernels take the mode at compile time)."""

import os
import subprocess
import sys

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["ncap", "ncap,gate", "ncap,gate,attn"])
def test_pos_sel_checks(mode):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-x", "-q", "tests/pos_sel_checks.py",
         # existing fused-vs-reference comparisons, now in this mode
         "tests/test_stream_ops.py::test_merge_forward_is_bit_identical",
         "tests/test_stream_ops.py::test_merge_backward_matches_autograd",
         "tests/test_stream_ops.py::"
         "test_head_model_fused_stream_ops_match_torch",
         "tests/test_model.py::test_cuda_backend_matches_reference"
         "[gated_sparse]",
         # the same comparison at a head configuration (two channels)
         "tests/test_gate_residual.py"],
        cwd=root, env={**os.environ, "SEAM_POS_SEL": mode},
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
