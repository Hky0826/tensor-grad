import numpy as np
import pytest

from tensor_grad import (
    AdamW,
    KVCache,
    MiniLlama,
    Tensor,
    TransformerConfig,
    cross_entropy,
    no_grad,
)

SMALL = TransformerConfig(vocab_size=16, d_model=12, n_heads=3, n_layers=2, d_ff=24, max_seq_len=16)


def _torch_forward(torch, model, params, tokens):
    """The same Llama-style forward pass written against torch ops only."""
    F = torch.nn.functional
    cfg = model.cfg
    weights = iter(params)

    def rms(x, w):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * w

    def rope(x):
        t = x.shape[2]
        c = torch.tensor(model.cos[:t])
        s = torch.tensor(model.sin[:t])
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * c - odd * s, even * s + odd * c), dim=-1).flatten(-2)

    x = next(weights)[torch.tensor(tokens)]
    batch, t, d = x.shape
    h, hd = cfg.n_heads, d // cfg.n_heads
    for _ in range(cfg.n_layers):
        n1, wq, wk, wv, wo, n2, wg, wu, wd = (next(weights) for _ in range(9))
        y = rms(x, n1)
        q, k, v = ((y @ w).reshape(batch, t, h, hd).permute(0, 2, 1, 3) for w in (wq, wk, wv))
        scores = rope(q) @ rope(k).transpose(-1, -2) / np.sqrt(hd)
        scores = scores + torch.triu(torch.full((t, t), -1e9), diagonal=1)
        ctx = (torch.softmax(scores, dim=-1) @ v).permute(0, 2, 1, 3).reshape(batch, t, d)
        x = x + ctx @ wo
        y = rms(x, n2)
        x = x + (F.silu(y @ wg) * (y @ wu)) @ wd
    final_norm, lm_head = weights
    return rms(x, final_norm) @ lm_head


@pytest.mark.parametrize("seed", [0, 1, 99])
def test_every_parameter_gradient_matches_pytorch(seed):
    torch = pytest.importorskip("torch")
    model = MiniLlama(SMALL, seed=seed)
    data = np.random.default_rng(seed).integers(0, SMALL.vocab_size, size=(2, 9))
    tokens, targets = data[:, :-1], data[:, 1:]

    logits = model.forward(tokens)
    loss = cross_entropy(logits, targets)
    loss.backward()

    params = [torch.tensor(p.data, requires_grad=True) for p in model.parameters()]
    t_logits = _torch_forward(torch, model, params, tokens)
    t_loss = torch.nn.functional.cross_entropy(
        t_logits.reshape(-1, SMALL.vocab_size), torch.tensor(targets).reshape(-1)
    )
    t_loss.backward()

    np.testing.assert_allclose(logits.data, t_logits.detach().numpy(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(loss.data, t_loss.detach().numpy(), atol=1e-5, rtol=0)
    for ours, theirs in zip(model.parameters(), params, strict=True):
        np.testing.assert_allclose(ours.grad, theirs.grad.numpy(), atol=1e-5, rtol=0)


def test_adamw_matches_pytorch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    init = [rng.normal(size=(4, 5)).astype(np.float32), rng.normal(size=(5,)).astype(np.float32)]
    ours = [Tensor(a.copy(), requires_grad=True) for a in init]
    theirs = [torch.tensor(a.copy(), requires_grad=True) for a in init]
    opt = AdamW(ours, lr=1e-2, weight_decay=0.1)
    # Weight decay applies to matrices only, not to vectors such as norm weights.
    t_opt = torch.optim.AdamW(
        [{"params": [theirs[0]], "weight_decay": 0.1}, {"params": [theirs[1]], "weight_decay": 0.0}],
        lr=1e-2,
    )
    for _ in range(10):
        for o, t in zip(ours, theirs, strict=True):
            g = (rng.normal(size=o.shape) * 3).astype(np.float32)
            o.grad = g.copy()
            t.grad = torch.tensor(g.copy())
        opt.step(clip_grad_norm=1.0)
        torch.nn.utils.clip_grad_norm_(theirs, 1.0)
        t_opt.step()
    for o, t in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(o.data, t.detach().numpy(), atol=1e-5, rtol=0)


@pytest.mark.parametrize("prefix,chunk", [(7, 1), (1, 1), (3, 4)])
def test_kv_cache_matches_full_recompute(prefix, chunk):
    model = MiniLlama(SMALL, seed=5)
    seq = np.random.default_rng(5).integers(0, SMALL.vocab_size, size=(2, 11))
    with no_grad():
        full = model.forward(seq).data
        cache = KVCache(SMALL.n_layers)
        model.forward(seq[:, :prefix], kv_cache=cache)
        for start in range(prefix, seq.shape[1], chunk):
            part = model.forward(seq[:, start : start + chunk], kv_cache=cache).data
            np.testing.assert_allclose(part, full[:, start : start + chunk], atol=1e-5, rtol=0)


def test_training_decreases_loss():
    model = MiniLlama(SMALL, seed=11)
    opt = AdamW(model.parameters(), lr=2e-2)
    x = np.array([[1, 2, 3, 4, 5, 6]])
    y = np.array([[2, 3, 4, 5, 6, 7]])
    losses = []
    for _ in range(25):
        model.zero_grad()
        loss = cross_entropy(model.forward(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.35


def test_generate_respects_limits():
    model = MiniLlama(SMALL, seed=1)
    assert model.generate([1, 2], max_new_tokens=0) == [1, 2]
    assert len(model.generate([1, 2], max_new_tokens=5)) == 7
    # A full context window can still predict one more token.
    assert len(model.generate([1], max_new_tokens=100)) == SMALL.max_seq_len + 1
    with pytest.raises(ValueError):
        model.generate([], max_new_tokens=1)
    with pytest.raises(ValueError):
        model.generate([1] * (SMALL.max_seq_len + 1), max_new_tokens=1)
    with pytest.raises(ValueError):
        model.forward(np.ones((1, SMALL.max_seq_len + 1), dtype=np.int64))


def test_sampling_is_seeded_and_top_k_one_is_greedy():
    model = MiniLlama(SMALL, seed=2)
    greedy = model.generate([1, 2], max_new_tokens=8)
    assert model.generate([1, 2], 8, temperature=5.0, top_k=1, seed=0) == greedy
    first = model.generate([1, 2], 8, temperature=1.5, seed=4)
    assert model.generate([1, 2], 8, temperature=1.5, seed=4) == first


def test_save_and_load_roundtrip(tmp_path):
    model = MiniLlama(SMALL, seed=3)
    model.save(tmp_path / "model.npz")
    loaded = MiniLlama.load(tmp_path / "model.npz")
    assert loaded.cfg == SMALL
    tokens = np.array([[1, 2, 3]])
    np.testing.assert_array_equal(model.forward(tokens).data, loaded.forward(tokens).data)


@pytest.mark.parametrize("kwargs", [{"d_model": 10, "n_heads": 3}, {"d_model": 12, "n_heads": 4}])
def test_config_rejects_bad_head_sizes(kwargs):
    with pytest.raises(ValueError):
        TransformerConfig(**kwargs)
