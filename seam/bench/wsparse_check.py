"""Checks and timings for baselines/wsparse.py (one GPU).

    PYTHONPATH=.:<circuit_sparsity checkout> python bench/wsparse_check.py [--skip-ref] [--bench]

1. sink attention (flex + lse gate) == their SDPAWithSink form, fwd + bwd;
2. a small WSGPT loaded into circuit_sparsity's GPT (strict state dict)
   gives the same logits (needs the circuit_sparsity checkout);
3. apply_weight_topk: exact counts and the per-neuron minimum;
4. the unembedding padded to a multiple of 64 (GPT-2's 50,257) == unpadded,
   logits and gradients, fp32;
5. --bench: matmul throughput at the layer shapes, torch.topk per site,
   and full train steps at the target config (compiled).
"""

from __future__ import annotations

import argparse
import time

import torch

from baselines import wsparse as W


def check_sink():
    torch.manual_seed(0)
    B, H, T, D = 2, 8, 256, 16
    q, k, v = (torch.randn(B, H, T, D, device="cuda", requires_grad=True)
               for _ in range(3))
    b = torch.randn(H, device="cuda", requires_grad=True)
    o1 = W.sink_attention(q, k, v, b, D ** -0.5)
    g = torch.randn_like(o1)
    d1 = torch.autograd.grad(o1, (q, k, v, b), g)
    o2 = W.sink_attention_ref(q, k, v, b, D ** -0.5)
    d2 = torch.autograd.grad(o2, (q, k, v, b), g)
    err = (o1 - o2).abs().max().item()
    gerr = max((a - c).abs().max().item() for a, c in zip(d1, d2))
    print(f"sink attention: max |out diff| {err:.2e}, max |grad diff| "
          f"{gerr:.2e}")
    assert err < 1e-4 and gerr < 1e-3


def check_vs_reference():
    from circuit_sparsity.inference.gpt import GPT, GPTConfig
    torch.manual_seed(0)
    c = W.WSConfig(n_layer=2, d_model=256, n_head=16, d_head=16, d_mlp=512)
    ours = W.WSGPT(c).cuda().float()
    with torch.no_grad():                       # non-trivial values
        ours.transformer.wpe.weight.normal_(0, 0.5)
        for blk in ours.transformer.h:
            blk.attn.attn_imp.sink_logit.normal_(0, 1)
    ref_cfg = GPTConfig(block_size=c.block_size, vocab_size=c.vocab_size,
                        n_layer=c.n_layer, n_head=c.n_head, d_head=c.d_head,
                        d_model=c.d_model, d_mlp=c.d_mlp, dropout=0.0,
                        bias=True, rms_norm=True, activation_type="gelu",
                        residual_activation_type="identity", afrac=c.afrac,
                        afrac_loctypes=c.afrac_loctypes, tied_unembed=False,
                        grad_checkpointing=False, enable_bigram_table=True,
                        learnable_bigram_table=True, d_pos_emb=c.d_pos_emb,
                        flash=True, sink=True)
    ref = GPT(ref_cfg).cuda().float()
    missing = ref.load_state_dict(ours.state_dict(), strict=True)
    print("reference GPT loads our state dict:", missing)
    idx = torch.randint(0, c.vocab_size, (4, c.block_size), device="cuda")
    with torch.no_grad():
        a = ours(idx)
        r = ref(idx)[0]
    err = (a - r).abs().max().item()
    print(f"logits vs reference GPT: max |diff| {err:.2e} (scale "
          f"{r.abs().max().item():.2f})")
    assert err < 1e-3 * max(1.0, r.abs().max().item())


def check_weight_topk():
    torch.manual_seed(0)
    c = W.WSConfig(n_layer=1, d_model=256, n_head=16, d_head=16, d_mlp=512)
    m = W.WSGPT(c).cuda()
    W.apply_weight_topk(m, 1 / 64, 1 / 8, 4)
    for n, p, kind, ndim in W.sparse_params(m):
        frac = 1 / 64 if kind == "layer" else 1 / 8
        nz = int((p != 0).sum())
        assert nz <= max(1, int(frac * p.numel())), (n, nz)
        if ndim is not None:
            per = (p != 0).sum(dim=1 - ndim) if ndim == 0 else \
                (p != 0).sum(dim=0)
            assert int(per.min()) >= 4, (n, int(per.min()))
    print("weight top-k: counts and min_alive OK")


def check_unembed_pad():
    torch.manual_seed(0)
    h = torch.randn(3, 37, 96, device="cuda", requires_grad=True)
    w = torch.randn(50257, 96, device="cuda", requires_grad=True)
    y1 = W.unembed(h, w)
    g = torch.randn_like(y1)
    d1 = torch.autograd.grad(y1, (h, w), g)
    y2 = torch.nn.functional.linear(h, w)
    d2 = torch.autograd.grad(y2, (h, w), g)
    err = (y1 - y2).abs().max().item()
    gerr = max(((a - c).abs().max() / c.abs().max()).item() for a, c in zip(d1, d2))
    print(f"padded unembedding: max |logit diff| {err:.2e}, max relative |grad diff| {gerr:.2e}")
    assert y1.shape == y2.shape and err < 1e-4 and gerr < 1e-4


def timeit(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def bench(batch: int, seq: int):
    c = W.WSConfig()
    N = batch * seq
    print(f"\n== bench: {c.n_layer}L d_model {c.d_model} d_mlp {c.d_mlp}, "
          f"micro-batch {batch} x {seq} = {N} tokens")
    x = torch.randn(N, c.d_in, device="cuda", dtype=torch.bfloat16)
    shapes = {"c_attn": (c.d_in, 3 * c.d_model), "attn c_proj":
              (c.d_model, c.d_model), "c_fc": (c.d_in, c.d_mlp),
              "mlp c_proj": (c.d_mlp, c.d_model)}
    for name, (k, n) in shapes.items():
        a = torch.randn(N, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        t = timeit(lambda: a @ w.t())
        print(f"  matmul {name:12s} [{N} x {k}] x [{k} x {n}]: {t*1e3:.3f} ms"
              f" = {2*N*k*n/t/1e12:.0f} TFLOPS")
    for site, width in [("attn_in/mlp_in", c.d_in), ("q/k/v/out", c.d_model),
                        ("mlp_neuron", c.d_mlp)]:
        z = torch.randn(N, width, device="cuda", dtype=torch.bfloat16,
                        requires_grad=True)
        t = timeit(lambda: W.abstopk(z, 0.25))
        print(f"  abstopk {site:15s} [{N} x {width}] fwd: {t*1e3:.3f} ms")
    del x
    m = W.WSGPT(c).cuda()
    f = torch.compile(m)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, eps=0.1, fused=True)
    idx = torch.randint(0, c.vocab_size, (batch, seq), device="cuda")

    def step():
        with torch.autocast("cuda", torch.bfloat16):
            loss = f(idx, idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    t = timeit(step, n=10, warm=3)
    flops = 6 * sum(p.numel() for n_, p in m.named_parameters()
                    if p.dim() == 2 and "wte" not in n_ and "bigram" not in n_
                    and "wpe" not in n_) * N
    print(f"  full train micro-step (fwd+bwd+Adam): {t*1e3:.1f} ms = "
          f"{N/t/1e3:.0f}k tok/s/GPU, {flops/t/1e12:.0f} TFLOPS model")
    tk = timeit(lambda: W.apply_weight_topk(m, 1 / 214, 8 / 214, 4), n=5,
                warm=2)
    print(f"  weight top-k (all {len(W.sparse_params(m))} tensors): "
          f"{tk*1e3:.1f} ms")
    print(f"  peak memory {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ref", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=256)
    a = ap.parse_args()
    check_sink()
    if not a.skip_ref:
        check_vs_reference()
    check_weight_topk()
    check_unembed_pad()
    if a.bench:
        bench(a.batch, a.seq)
