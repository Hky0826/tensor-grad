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

1. **Autograd (`tensor_grad/tensor.py`):** each operation records its parents and a vector-Jacobian product. `backward()` sorts the graph topologically without recursion, sums gradients over broadcast dimensions and accumulates them into the leaves.
2. **RoPE and KV-cache (`tensor_grad/transformer.py`):** `apply_rope` rotates pairs of dimensions, and its gradient is the inverse rotation. `KVCache` keeps `(batch, heads, time, head_dim)` arrays per layer, so a decoding step attends to stored keys and values instead of recomputing them.
3. **Pretrained weights (`tensor_grad/pretrained.py`):** `.safetensors` files are memory-mapped and copied into the model. Hugging Face pairs RoPE dimensions differently, so query and key weights are reordered once while loading.
4. **Parity tests (`tests/`):** ops, model gradients and the optimizer are compared with PyTorch.
