import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_grad import (
    AdamW,
    BPETokenizer,
    KVCache,
    MiniLlama,
    Tensor,
    TransformerConfig,
    cross_entropy,
    embedding,
    no_grad,
)


def _pytorch_rope(x: torch.Tensor, cos: np.ndarray, sin: np.ndarray) -> torch.Tensor:
    t = x.shape[2]
    c = torch.tensor(cos[:t], dtype=torch.float32)[None, None, :, :]
    s = torch.tensor(sin[:t], dtype=torch.float32)[None, None, :, :]
    xe = x[..., 0::2]
    xo = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xe * s + xo * c
    return out


def test_autograd_ops_match_pytorch_gradients() -> None:
    rng = np.random.default_rng(123)
    a_np = rng.normal(size=(2, 3, 8)).astype(np.float32)
    b_np = rng.normal(size=(8, 6)).astype(np.float32)
    bias_np = rng.normal(size=(1, 1, 6)).astype(np.float32)
    w_rms_np = rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)
    targets_np = np.array([[1, 4, 2], [5, 0, 3]], dtype=np.int64)

    # tensor-grad forward & backward
    a = Tensor(a_np, requires_grad=True)
    b = Tensor(b_np, requires_grad=True)
    bias = Tensor(bias_np, requires_grad=True)
    w_rms = Tensor(w_rms_np, requires_grad=True)

    logits = (a.rms_norm(w_rms).silu() @ b) + bias
    loss = cross_entropy(logits, targets_np)
    loss.backward()

    # PyTorch reference
    ta = torch.tensor(a_np, requires_grad=True)
    tb = torch.tensor(b_np, requires_grad=True)
    tbias = torch.tensor(bias_np, requires_grad=True)
    tw_rms = torch.tensor(w_rms_np, requires_grad=True)

    ms = (ta * ta).mean(dim=-1, keepdim=True)
    t_norm = ta * torch.rsqrt(ms + 1e-6) * tw_rms
    t_logits = (F.silu(t_norm) @ tb) + tbias
    t_loss = F.cross_entropy(t_logits.reshape(-1, 6), torch.tensor(targets_np).reshape(-1))
    t_loss.backward()

    assert np.allclose(loss.data, t_loss.detach().numpy(), atol=1e-5)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-5)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-5)
    assert np.allclose(bias.grad, tbias.grad.numpy(), atol=1e-5)
    assert np.allclose(w_rms.grad, tw_rms.grad.numpy(), atol=1e-5)


def test_full_minilama_block_matches_pytorch_gradients() -> None:
    cfg = TransformerConfig(vocab_size=16, d_model=12, n_heads=3, n_layers=1, d_ff=24, max_seq_len=16)
    model = MiniLlama(cfg, seed=99)

    tokens = np.array([[1, 4, 7, 2, 9]], dtype=np.int64)
    targets = np.array([[4, 7, 2, 9, 3]], dtype=np.int64)

    model.zero_grad()
    logits = model.forward(tokens)
    loss = cross_entropy(logits, targets)
    loss.backward()

    # Mirror exact weights into PyTorch
    t_emb = torch.tensor(model.tok_emb.data, requires_grad=True)
    blk = model.blocks[0]
    t_n1 = torch.tensor(blk.norm1_w.data, requires_grad=True)
    t_wq = torch.tensor(blk.attn.wq.data, requires_grad=True)
    t_wk = torch.tensor(blk.attn.wk.data, requires_grad=True)
    t_wv = torch.tensor(blk.attn.wv.data, requires_grad=True)
    t_wo = torch.tensor(blk.attn.wo.data, requires_grad=True)
    t_n2 = torch.tensor(blk.norm2_w.data, requires_grad=True)
    t_wg = torch.tensor(blk.mlp.w_gate.data, requires_grad=True)
    t_wu = torch.tensor(blk.mlp.w_up.data, requires_grad=True)
    t_wd = torch.tensor(blk.mlp.w_down.data, requires_grad=True)
    t_fn = torch.tensor(model.final_norm_w.data, requires_grad=True)
    t_lm = torch.tensor(model.lm_head.data, requires_grad=True)

    def rms(x, w):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * w

    x = t_emb[torch.tensor(tokens)]
    h1 = rms(x, t_n1)
    B, T, D = h1.shape
    H, HD = cfg.n_heads, D // cfg.n_heads
    q = (h1 @ t_wq).reshape(B, T, H, HD).permute(0, 2, 1, 3)
    k = (h1 @ t_wk).reshape(B, T, H, HD).permute(0, 2, 1, 3)
    v = (h1 @ t_wv).reshape(B, T, H, HD).permute(0, 2, 1, 3)
    q = _pytorch_rope(q, model.cos, model.sin)
    k = _pytorch_rope(k, model.cos, model.sin)
    scores = (q @ k.transpose(-1, -2)) / np.sqrt(HD)
    mask = torch.triu(torch.full((T, T), -1e9), diagonal=1)
    attn = torch.softmax(scores + mask, dim=-1)
    ctx = (attn @ v).permute(0, 2, 1, 3).reshape(B, T, D) @ t_wo
    h = x + ctx
    h2 = rms(h, t_n2)
    mlp_out = (F.silu(h2 @ t_wg) * (h2 @ t_wu)) @ t_wd
    out = rms(h + mlp_out, t_fn) @ t_lm
    t_loss = F.cross_entropy(out.reshape(-1, cfg.vocab_size), torch.tensor(targets).reshape(-1))
    t_loss.backward()

    assert np.allclose(loss.data, t_loss.detach().numpy(), atol=1e-5)
    assert np.allclose(model.lm_head.grad, t_lm.grad.numpy(), atol=1e-5)
    assert np.allclose(blk.attn.wq.grad, t_wq.grad.numpy(), atol=1e-5)
    assert np.allclose(blk.mlp.w_gate.grad, t_wg.grad.numpy(), atol=1e-5)
    assert np.allclose(model.tok_emb.grad, t_emb.grad.numpy(), atol=1e-5)


def test_kv_cache_matches_full_recompute_and_bpe_roundtrips() -> None:
    tok = BPETokenizer()
    sample = "transformer attention rotary embeddings rmsnorm swiglu kv-cache! 🚀"
    tok.train(sample * 8, target_vocab_size=280)
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample
    assert len(ids) < len(sample.encode("utf-8"))

    cfg = TransformerConfig(vocab_size=tok.vocab_size, d_model=16, n_heads=2, n_layers=2, d_ff=32, max_seq_len=32)
    model = MiniLlama(cfg, seed=5)
    seq = ids[:8]

    with no_grad():
        full_logits = model.forward(np.array([seq], dtype=np.int64)).data[0, -1]

        cache = KVCache(cfg.n_layers)
        _ = model.forward(np.array([seq[:-1]], dtype=np.int64), kv_cache=cache)
        inc_logits = model.forward(np.array([[seq[-1]]], dtype=np.int64), kv_cache=cache).data[0, -1]

    assert np.allclose(full_logits, inc_logits, atol=1e-5)


def test_training_decreases_loss() -> None:
    cfg = TransformerConfig(vocab_size=24, d_model=16, n_heads=2, n_layers=1, d_ff=32, max_seq_len=16)
    model = MiniLlama(cfg, seed=11)
    opt = AdamW(model.parameters(), lr=2e-2)
    x = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.int64)
    y = np.array([[2, 3, 4, 5, 6, 7]], dtype=np.int64)

    losses = []
    for _ in range(25):
        model.zero_grad()
        loss = cross_entropy(model.forward(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
    assert losses[-1] < losses[0] * 0.35
