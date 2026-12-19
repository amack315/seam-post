"""The weight-sparse baseline (seam/baselines/wsparse.py) behind the interface of models.py.

    m = load_model("wsparse:<dir with final_model.pt and beeg_config.json>", val_path)

The model: a GPT whose weight matrices are ~99.5% exactly zero and whose MLP keeps, at every position, only the
1,024 largest-magnitude of its 4,096 neuron values, 12 layers; trained on the same FineWeb-Edu data with the same
GPT-2 tokenizer as SEAM. It takes the same inputs as SEAM ([EOT] + prompt) and the same text-loss windows, and runs
in fp32.

THE SINK ATTENTION runs as `sink_attention_sdpa` below. The sink of head h is a virtual key of logit b_h and value
0 in the softmax denominator. Written as a real key: every query gets one extra coordinate equal to 1, every real key
a 0 there, and a prepended sink key that is 0 except b_h / scale in that coordinate, with a zero value row; the causal
mask is then the lower-right one (query i sees the sink and keys 0..i). That is one call of torch's fused
scaled-dot-product attention (the memory-efficient kernel, fp32, any input shape, no compile). Below 128 positions
the reference form (baselines.wsparse.sink_attention_ref, their SDPAWithSink, which materializes the fp32 score
matrix) is as fast and is used. Measured on an H200 (tests/test_edges_dense.py): one attention call [8 x 150 heads x
1024 x 16] 23.8 ms -> 5.2 ms, a whole forward of 8 x 1024 tokens 0.565 -> 0.333 s; on the capital prompts the logits
equal the reference's to 1e-5, and the text loss over 8 x 1024 validation tokens is 3.66937 against 3.66927.
Per-position logits of long inputs do NOT agree to fp32 rounding with ANY other implementation: AbsTopK has
near-ties (entries a few 1e-6 apart at the selection boundary), a rounding-level difference flips a selection, and
the change spreads to later positions through attention. At 1024 tokens 91% of positions differ by > 0.01 in some
logit between the two attentions, and 86% between the reference and itself with the token embedding perturbed by
1e-7 relative; the loss moves by 1e-4 and 3e-4. The compiled flex-attention form of baselines.wsparse compiles once
per input shape, and the analysis feeds many shapes.
"""
from __future__ import annotations

import dataclasses
import json
import os

import torch
import torch.nn.functional as F

from models import SeamModel

REF_BELOW = 128          # positions; shorter inputs use the reference form


def sink_attention_sdpa(q, k, v, sink_logit, scale):
    """Causal softmax attention with a per-head sink of logit sink_logit[h] and value 0. q, k, v: [B, H, T, D]."""
    from torch.nn.attention.bias import causal_lower_right
    B, H, T, D = q.shape
    if T < REF_BELOW:
        from baselines.wsparse import sink_attention_ref
        return sink_attention_ref(q, k, v, sink_logit, scale)
    Dp = -(-(D + 1) // 8) * 8                      # the kernel wants a head size that is a multiple of 8
    qa = q.new_zeros(B, H, T, Dp)
    qa[..., :D] = q
    qa[..., D] = 1.0
    ka = k.new_zeros(B, H, T + 1, Dp)
    ka[:, :, 1:, :D] = k
    ka[:, :, 0, D] = (sink_logit.to(k.dtype) / scale).view(1, H).expand(B, H)
    va = F.pad(v, (0, 0, 1, 0))                    # value 0 for the sink
    return F.scaled_dot_product_attention(qa, ka, va, attn_mask=causal_lower_right(T, T + 1), scale=scale)


class _Wrap(torch.nn.Module):
    """WSGPT returning SEAM's output dict: model(x) -> {"logits"}, model(x, y) -> {"loss"}."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, y=None):
        if y is None:
            return {"logits": self.net(x)}
        return {"loss": self.net(x, y)}


class WSparseModel(SeamModel):
    kind = "wsparse"

    def __init__(self, path, val_path):
        from baselines import wsparse as W
        from countries import val_windows
        W.sink_attention = sink_attention_sdpa
        cfg = json.load(open(os.path.join(path, "beeg_config.json")))
        c = W.WSConfig(**{f.name: cfg[f.name] for f in dataclasses.fields(W.WSConfig) if f.name in cfg})
        net = W.WSGPT(c)
        net.load_state_dict(torch.load(os.path.join(path, "final_model.pt"), map_location="cpu", weights_only=True))
        self.model = _Wrap(net).cuda().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.w_ctrl = val_windows(val_path, 4)
