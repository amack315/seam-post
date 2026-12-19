"""These tests live outside seam/tests (the circuit analysis is a
self-contained folder), so they are not collected by a bare `pytest`. Run
them from seam/ with

    pytest analysis/circuits/search/tests

(on a machine without a GPU with SEAM_CIRC_REF=1: the reference paths
instead of the Triton kernels; the kernel tests are skipped).
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "..", ".."))   # seam/


@pytest.fixture(autouse=True)
def _determinism():
    torch.manual_seed(0)
