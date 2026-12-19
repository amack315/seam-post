"""Triton activation helpers shared by the fused MLP kernels."""

from __future__ import annotations

import triton
import triton.language as tl

_ACT_GELU = 0
_ACT_RELU = 1


@triton.jit
def _act(x, KIND: tl.constexpr):
    if KIND == 0:  # exact GELU: x * Phi(x)
        return x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    else:
        return tl.maximum(x, 0.0)


@triton.jit
def _act_grad(x, KIND: tl.constexpr):
    if KIND == 0:
        cdf = 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
        return cdf + x * pdf
    else:
        return (x > 0).to(tl.float32)
