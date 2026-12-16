from __future__ import annotations

import math
from dataclasses import dataclass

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


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    positions = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(positions, freqs)  # (max_seq_len, half)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(
    x: Tensor, cos: np.ndarray, sin: np.ndarray, offset: int = 0
) -> Tensor:
    """
    Differentiable Rotary Position Embedding on shape (B, H, T, head_dim).
    Rotates pairs (x[..., 0::2], x[..., 1::2]).
    """
    _, _, t, hd = x.shape
    c = cos[offset : offset + t][None, None, :, :]  # (1, 1, T, hd/2)
    s = sin[offset : offset + t][None, None, :, :]

    x_even = x.data[..., 0::2]
    x_odd = x.data[..., 1::2]
    out_data = np.empty_like(x.data)
    out_data[..., 0::2] = x_even * c - x_odd * s
    out_data[..., 1::2] = x_even * s + x_odd * c

    out = Tensor(out_data, requires_grad=x.requires_grad, _children=(x,), _op="rope")

    def _bw() -> None:
        if out.grad is None or not x.requires_grad:
            return
        g_even = out.grad[..., 0::2]
        g_odd = out.grad[..., 1::2]
        gx = np.empty_like(x.data)
        gx[..., 0::2] = g_even * c + g_odd * s
        gx[..., 1::2] = -g_even * s + g_odd * c
        x._accumulate_grad(gx)

    out._backward = _bw
    return out


class KVCache:
    """Per-layer key/value cache enabling O(1)-per-token incremental decoding."""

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
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = np.concatenate([self.keys[layer_idx], k], axis=2)
            self.values[layer_idx] = np.concatenate([self.values[layer_idx], v], axis=2)
        return self.keys[layer_idx], self.values[layer_idx]


def _init_weight(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> Tensor:
    return Tensor(rng.normal(0.0, std, size=shape).astype(np.float32), requires_grad=True)


class CausalSelfAttention:
    def __init__(self, cfg: TransformerConfig, layer_idx: int, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.head_dim = cfg.d_model // cfg.n_heads
        std = 1.0 / math.sqrt(cfg.d_model)
        self.wq = _init_weight(rng, (cfg.d_model, cfg.d_model), std)
        self.wk = _init_weight(rng, (cfg.d_model, cfg.d_model), std)
        self.wv = _init_weight(rng, (cfg.d_model, cfg.d_model), std)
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
        h = self.cfg.n_heads
        hd = self.head_dim
        offset = kv_cache.layer_seq_len(self.layer_idx) if kv_cache is not None else 0

        q = (x @ self.wq).reshape(bsz, t, h, hd).transpose(0, 2, 1, 3)
        k = (x @ self.wk).reshape(bsz, t, h, hd).transpose(0, 2, 1, 3)
        v = (x @ self.wv).reshape(bsz, t, h, hd).transpose(0, 2, 1, 3)

        q = apply_rope(q, cos, sin, offset=offset)
        k = apply_rope(k, cos, sin, offset=offset)

        if kv_cache is not None:
            k_full, v_full = kv_cache.update(self.layer_idx, k.data, v.data)
            k = Tensor(k_full, requires_grad=False)
            v = Tensor(v_full, requires_grad=False)

        total_t = k.shape[2]
        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(hd))

        # Causal mask: position offset+i can attend to 0..=offset+i
        if t > 1 or offset == 0:
            q_pos = np.arange(offset, offset + t)[:, None]
            k_pos = np.arange(total_t)[None, :]
            mask = np.where(k_pos <= q_pos, 0.0, -1e9).astype(np.float32)
            scores = scores + Tensor(mask[None, None, :, :], requires_grad=False)

        attn = scores.softmax(axis=-1)
        ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(bsz, t, d)
        return ctx @ self.wo


class SwiGLUMLP:
    def __init__(self, cfg: TransformerConfig, rng: np.random.Generator) -> None:
        std = 1.0 / math.sqrt(cfg.d_model)
        self.w_gate = _init_weight(rng, (cfg.d_model, cfg.d_ff), std)
        self.w_up = _init_weight(rng, (cfg.d_model, cfg.d_ff), std)
        self.w_down = _init_weight(rng, (cfg.d_ff, cfg.d_model), std / math.sqrt(2 * cfg.n_layers))

    def parameters(self) -> list[Tensor]:
        return [self.w_gate, self.w_up, self.w_down]

    def forward(self, x: Tensor) -> Tensor:
        return ((x @ self.w_gate).silu() * (x @ self.w_up)) @ self.w_down


class TransformerBlock:
    def __init__(self, cfg: TransformerConfig, layer_idx: int, rng: np.random.Generator) -> None:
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
        h = x + self.attn.forward(x.rms_norm(self.norm1_w), cos, sin, kv_cache=kv_cache)
        return h + self.mlp.forward(h.rms_norm(self.norm2_w))


class MiniLlama:
    """Decoder-only Llama-style Transformer built purely on tensor-grad."""

    def __init__(self, cfg: TransformerConfig, seed: int = 42) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.tok_emb = _init_weight(rng, (cfg.vocab_size, cfg.d_model), 0.02)
        self.blocks = [TransformerBlock(cfg, i, rng) for i in range(cfg.n_layers)]
        self.final_norm_w = Tensor(np.ones(cfg.d_model, dtype=np.float32), requires_grad=True)
        self.lm_head = _init_weight(rng, (cfg.d_model, cfg.vocab_size), 1.0 / math.sqrt(cfg.d_model))
        self.cos, self.sin = precompute_rope_freqs(
            cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )

    def parameters(self) -> list[Tensor]:
        params = [self.tok_emb]
        for b in self.blocks:
            params.extend(b.parameters())
        params.extend([self.final_norm_w, self.lm_head])
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(self, token_ids: np.ndarray, kv_cache: KVCache | None = None) -> Tensor:
        x = embedding(self.tok_emb, token_ids)
        for blk in self.blocks:
            x = blk.forward(x, self.cos, self.sin, kv_cache=kv_cache)
        return x.rms_norm(self.final_norm_w) @ self.lm_head

    def generate(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        out = list(prompt_ids)
        with no_grad():
            cache = KVCache(self.cfg.n_layers)
            # Prefill prompt
            logits = self.forward(np.array([out], dtype=np.int64), kv_cache=cache)
            next_tok = int(np.argmax(logits.data[0, -1]))
            out.append(next_tok)
            # Decode one token per step using KV cache
            for _ in range(max_new_tokens - 1):
                if cache.seq_len >= self.cfg.max_seq_len:
                    break
                logits = self.forward(np.array([[next_tok]], dtype=np.int64), kv_cache=cache)
                next_tok = int(np.argmax(logits.data[0, -1]))
                out.append(next_tok)
        return out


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
