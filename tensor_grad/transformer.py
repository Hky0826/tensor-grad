from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tensor_grad.tensor import Tensor, embedding, no_grad


@dataclass
class TransformerConfig:
    vocab_size: int = 320
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    n_kv_heads: int | None = None  # None: one key/value head per query head
    norm_eps: float = 1e-6
    tie_embeddings: bool = False  # use the token embedding as the output layer too

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head size (d_model // n_heads) must be even for RoPE")


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(half) * 2.0 / head_dim))
    positions = np.arange(max_seq_len)
    angles = np.outer(positions, freqs)  # (max_seq_len, half)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(
    x: Tensor, cos: np.ndarray, sin: np.ndarray, offset: int = 0
) -> Tensor:
    """
    Differentiable Rotary Position Embedding on shape (B, H, T, head_dim).
    Rotates pairs (x[..., 0::2], x[..., 1::2]).
    """
    t = x.shape[2]
    c = cos[offset : offset + t][None, None, :, :]  # (1, 1, T, hd/2)
    s = sin[offset : offset + t][None, None, :, :]

    x_even = x.data[..., 0::2]
    x_odd = x.data[..., 1::2]
    out_data = np.empty_like(x.data)
    out_data[..., 0::2] = x_even * c - x_odd * s
    out_data[..., 1::2] = x_even * s + x_odd * c

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        # A rotation is orthogonal, so its vector-Jacobian product is the inverse rotation.
        g_even = g[..., 0::2]
        g_odd = g[..., 1::2]
        gx = np.empty_like(g)
        gx[..., 0::2] = g_even * c + g_odd * s
        gx[..., 1::2] = -g_even * s + g_odd * c
        return (gx,)

    return Tensor._make(out_data, (x,), backward, "rope")


class KVCache:
    """Per-layer key/value cache for incremental decoding.

    Each new token attends to the cached keys and values instead of recomputing them,
    so a step costs O(T) in the current length T rather than O(T^2).
    Inference only: cached entries carry no gradient.
    """

    def __init__(self, n_layers: int) -> None:
        self.keys: list[np.ndarray | None] = [None] * n_layers
        self.values: list[np.ndarray | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        k0 = self.keys[0]
        return 0 if k0 is None else int(k0.shape[2])

    def layer_seq_len(self, layer_idx: int) -> int:
        kl = self.keys[layer_idx]
        return 0 if kl is None else int(kl.shape[2])

    def update(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        past_k, past_v = self.keys[layer_idx], self.values[layer_idx]
        if past_k is not None and past_v is not None:
            k = np.concatenate([past_k, k], axis=2)
            v = np.concatenate([past_v, v], axis=2)
        self.keys[layer_idx], self.values[layer_idx] = k, v
        return k, v


def _init_weight(rng: np.random.Generator | None, shape: tuple[int, ...], std: float) -> Tensor:
    if rng is None:  # the weights are about to be loaded
        return Tensor(np.zeros(shape, dtype=np.float32), requires_grad=True)
    return Tensor(rng.normal(0.0, std, size=shape).astype(np.float32), requires_grad=True)


class CausalSelfAttention:
    def __init__(self, cfg: TransformerConfig, layer_idx: int, rng: np.random.Generator | None) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads or cfg.n_heads
        kv_dim = self.n_kv_heads * self.head_dim
        std = 1.0 / math.sqrt(cfg.d_model)
        self.wq = _init_weight(rng, (cfg.d_model, cfg.d_model), std)
        self.wk = _init_weight(rng, (cfg.d_model, kv_dim), std)
        self.wv = _init_weight(rng, (cfg.d_model, kv_dim), std)
        self.wo = _init_weight(rng, (cfg.d_model, cfg.d_model), std / math.sqrt(2 * cfg.n_layers))

    def parameters(self) -> list[Tensor]:
        return [self.wq, self.wk, self.wv, self.wo]

    def forward(
        self,
        x: Tensor,
        cos: np.ndarray,
        sin: np.ndarray,
        kv_cache: KVCache | None = None,
    ) -> Tensor:
        bsz, t, d = x.shape
        h, kv = self.cfg.n_heads, self.n_kv_heads
        hd = self.head_dim
        offset = kv_cache.layer_seq_len(self.layer_idx) if kv_cache is not None else 0

        q = (x @ self.wq).reshape(bsz, t, h, hd).transpose(0, 2, 1, 3)
        k = (x @ self.wk).reshape(bsz, t, kv, hd).transpose(0, 2, 1, 3)
        v = (x @ self.wv).reshape(bsz, t, kv, hd).transpose(0, 2, 1, 3)

        q = apply_rope(q, cos, sin, offset=offset)
        k = apply_rope(k, cos, sin, offset=offset)

        if kv_cache is not None:
            k_full, v_full = kv_cache.update(self.layer_idx, k.data, v.data)
            k = Tensor(k_full, requires_grad=False)
            v = Tensor(v_full, requires_grad=False)

        total_t = k.shape[2]
        if kv != h:
            # Grouped-query attention: h // kv query heads share each key/value head.
            # The extra axis of size 1 broadcasts over the group.
            q = q.reshape(bsz, kv, h // kv, t, hd)
            k = k.reshape(bsz, kv, 1, total_t, hd)
            v = v.reshape(bsz, kv, 1, total_t, hd)
        scores = (q @ k.swapaxes(-1, -2)) * (1.0 / math.sqrt(hd))

        # Causal mask: position offset+i can attend to 0..=offset+i
        if t > 1 or offset == 0:
            q_pos = np.arange(offset, offset + t)[:, None]
            k_pos = np.arange(total_t)[None, :]
            mask = np.where(k_pos <= q_pos, 0.0, -1e9).astype(np.float32)
            scores = scores + Tensor(mask)

        attn = scores.softmax(axis=-1)
        ctx = (attn @ v).reshape(bsz, h, t, hd).transpose(0, 2, 1, 3).reshape(bsz, t, d)
        return ctx @ self.wo


class SwiGLUMLP:
    def __init__(self, cfg: TransformerConfig, rng: np.random.Generator | None) -> None:
        std = 1.0 / math.sqrt(cfg.d_model)
        self.w_gate = _init_weight(rng, (cfg.d_model, cfg.d_ff), std)
        self.w_up = _init_weight(rng, (cfg.d_model, cfg.d_ff), std)
        self.w_down = _init_weight(rng, (cfg.d_ff, cfg.d_model), std / math.sqrt(2 * cfg.n_layers))

    def parameters(self) -> list[Tensor]:
        return [self.w_gate, self.w_up, self.w_down]

    def forward(self, x: Tensor) -> Tensor:
        return ((x @ self.w_gate).silu() * (x @ self.w_up)) @ self.w_down


class TransformerBlock:
    def __init__(self, cfg: TransformerConfig, layer_idx: int, rng: np.random.Generator | None) -> None:
        self.norm_eps = cfg.norm_eps
        self.norm1_w = Tensor(np.ones(cfg.d_model, dtype=np.float32), requires_grad=True)
        self.attn = CausalSelfAttention(cfg, layer_idx, rng)
        self.norm2_w = Tensor(np.ones(cfg.d_model, dtype=np.float32), requires_grad=True)
        self.mlp = SwiGLUMLP(cfg, rng)

    def parameters(self) -> list[Tensor]:
        return [self.norm1_w, *self.attn.parameters(), self.norm2_w, *self.mlp.parameters()]

    def forward(
        self,
        x: Tensor,
        cos: np.ndarray,
        sin: np.ndarray,
        kv_cache: KVCache | None = None,
    ) -> Tensor:
        h = x + self.attn.forward(x.rms_norm(self.norm1_w, self.norm_eps), cos, sin, kv_cache=kv_cache)
        return h + self.mlp.forward(h.rms_norm(self.norm2_w, self.norm_eps))


class MiniLlama:
    """Decoder-only Llama-style Transformer built purely on tensor-grad."""

    def __init__(self, cfg: TransformerConfig, seed: int | None = 42) -> None:
        """Initialises random weights from `seed`, or zeros if `seed` is None."""
        self.cfg = cfg
        rng = None if seed is None else np.random.default_rng(seed)
        self.tok_emb = _init_weight(rng, (cfg.vocab_size, cfg.d_model), 0.02)
        self.blocks = [TransformerBlock(cfg, i, rng) for i in range(cfg.n_layers)]
        self.final_norm_w = Tensor(np.ones(cfg.d_model, dtype=np.float32), requires_grad=True)
        self.lm_head = (
            None
            if cfg.tie_embeddings
            else _init_weight(rng, (cfg.d_model, cfg.vocab_size), 1.0 / math.sqrt(cfg.d_model))
        )
        self.cos, self.sin = precompute_rope_freqs(
            cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )

    def parameters(self) -> list[Tensor]:
        params = [self.tok_emb]
        for b in self.blocks:
            params.extend(b.parameters())
        params.append(self.final_norm_w)
        if self.lm_head is not None:
            params.append(self.lm_head)
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(
        self, token_ids: np.ndarray, kv_cache: KVCache | None = None, last_only: bool = False
    ) -> Tensor:
        """Returns (batch, time, vocab) logits for (batch, time) token ids.

        With `last_only`, only the final position is projected onto the vocabulary.
        """
        past = kv_cache.seq_len if kv_cache is not None else 0
        total = past + token_ids.shape[1]
        if total > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {total} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        x = embedding(self.tok_emb, token_ids)
        for blk in self.blocks:
            x = blk.forward(x, self.cos, self.sin, kv_cache=kv_cache)
        if last_only:
            x = x[:, -1:]
        head = self.lm_head if self.lm_head is not None else self.tok_emb.transpose()
        return x.rms_norm(self.final_norm_w, self.cfg.norm_eps) @ head

    def generate(self, prompt_ids: list[int], max_new_tokens: int, **sampling: Any) -> list[int]:
        """Returns the prompt followed by the ids from `stream`, which documents the options."""
        return list(prompt_ids) + list(self.stream(prompt_ids, max_new_tokens, **sampling))

    def stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        seed: int | None = None,
        stop_ids: Collection[int] = (),
    ) -> Iterator[int]:
        """Yields up to `max_new_tokens` ids that continue the prompt, as they are generated.

        `temperature=0` picks the most likely token; higher values sample, optionally
        from only the `top_k` most likely. Stops early at `max_seq_len`, or before
        yielding an id in `stop_ids`.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        if len(prompt_ids) > self.cfg.max_seq_len:
            raise ValueError("prompt is longer than max_seq_len")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1")
        rng = np.random.default_rng(seed)
        cache = KVCache(self.cfg.n_layers)
        step_input = list(prompt_ids)
        for _ in range(max_new_tokens):
            if cache.seq_len + len(step_input) > self.cfg.max_seq_len:
                return
            # Not held across `yield`, which would switch gradients off for the caller.
            with no_grad():
                logits = self.forward(np.array([step_input]), kv_cache=cache, last_only=True)
            next_tok = _sample(logits.data[0, -1], temperature, top_k, rng)
            if next_tok in stop_ids:
                return
            yield next_tok
            step_input = [next_tok]

    def save(self, path: str | Path) -> None:
        """Writes the config and weights to a `.npz` file."""
        arrays: dict[str, Any] = {f"p{i}": p.data for i, p in enumerate(self.parameters())}
        config = np.array(json.dumps(asdict(self.cfg)))
        with open(path, "wb") as f:
            np.savez(f, config=config, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> MiniLlama:
        with np.load(path, allow_pickle=False) as data:
            model = cls(TransformerConfig(**json.loads(str(data["config"]))), seed=None)
            for i, p in enumerate(model.parameters()):
                weights = data[f"p{i}"]
                if weights.shape != p.shape:
                    raise ValueError(f"parameter {i}: expected {p.shape}, got {weights.shape}")
                p.data[...] = weights
        return model


def _sample(
    logits: np.ndarray, temperature: float, top_k: int | None, rng: np.random.Generator
) -> int:
    if temperature == 0.0:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / temperature
    if top_k is not None and top_k < scaled.size:
        kth = np.partition(scaled, -top_k)[-top_k]
        scaled = np.where(scaled >= kth, scaled, -np.inf)
    probs = np.exp(scaled - np.max(scaled))
    return int(rng.choice(scaled.size, p=probs / probs.sum()))


class AdamW:
    def __init__(
        self,
        params: list[Tensor],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.step_num = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self, clip_grad_norm: float | None = 1.0) -> None:
        self.step_num += 1
        if clip_grad_norm is not None:
            sq_sum = sum(
                float(np.sum(p.grad * p.grad))
                for p in self.params
                if p.grad is not None
            )
            norm = math.sqrt(sq_sum)
            if norm > clip_grad_norm:
                scale = clip_grad_norm / (norm + 1e-6)
                for p in self.params:
                    if p.grad is not None:
                        p.grad *= scale

        bc1 = 1.0 - (self.b1 ** self.step_num)
        bc2 = 1.0 - (self.b2 ** self.step_num)
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if p.data.ndim >= 2 and self.wd > 0.0:
                p.data -= self.lr * self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
