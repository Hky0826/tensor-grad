# `tensor-grad` Architecture

```mermaid
flowchart TB
    Corpus["Raw UTF-8 Text"] --> BPE["BPETokenizer (Byte-Level Pair Merges)"]
    BPE --> Emb["Embedding Table"]
    Emb --> Block["TransformerBlock x N"]
    subgraph Block
      RMS1["RMSNorm"] --> Attn["CausalSelfAttention + RoPE + KVCache"]
      Attn --> Res1["Residual Add"]
      Res1 --> RMS2["RMSNorm"]
      RMS2 --> SwiGLU["SwiGLU MLP (silu(xW_g) * xW_u)W_d"]
    end
    Block --> Head["RMSNorm + LM Head"]
    Head --> Loss["Fused Cross-Entropy -> Tensor.backward() DAG"]
    Loss --> AdamW["AdamW + Grad Clipping"]
```

## Key Implementation Details

1. **Broadcast-Aware Reverse-Mode Autograd (`tensor_grad/tensor.py`):** Builds a dynamic topological computation graph over `np.float32` arrays, automatically reducing broadcasted dimensions (`_unbroadcast`) during backpropagation and providing fused numerically stable `cross_entropy` and `rms_norm`.
2. **Differentiable RoPE & Incremental KV-Cache (`tensor_grad/transformer.py`):** `apply_rope` rotates even/odd dimension pairs with exact inverse rotation gradients in `_bw()`, while `KVCache` caches `(B, H, T, head_dim)` tensors per layer for exact $O(1)$-per-step decoding.
3. **PyTorch Numerical Gradient Parity:** Verified against `torch.autograd` to `1e-5` tolerance across ops and a full multi-head RoPE + SwiGLU Transformer block.
