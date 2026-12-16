# tensor-grad

A **reverse-mode automatic differentiation engine**, byte-level **BPE tokenizer**, and **Llama-style Decoder Transformer** (RoPE, RMSNorm, SwiGLU, Causal Self-Attention with KV-Cache, and AdamW) built from scratch over NumPy—verified against `PyTorch` (`torch.autograd`) to `1e-5` numerical gradient parity.

## Key Engineering Highlights

- **Broadcast-Aware Reverse-Mode Autograd (`tensor_grad/tensor.py`):** Dynamic computation graph with topological `backward()`, automatic broadcast reduction (`_unbroadcast`), `no_grad()` context, and fused numerically stable `cross_entropy`, `rms_norm`, `silu`, `softmax`, and `embedding`.
- **Byte-Level BPE Tokenizer (`tensor_grad/bpe.py`):** Trains pair-merge vocabularies from raw UTF-8 bytes (`256` base bytes + learned merges) with lossless Unicode/emoji round-trip encoding and JSON serialization.
- **Modern Decoder Transformer (`tensor_grad/transformer.py`):**
  - Differentiable **Rotary Position Embeddings (RoPE)** with exact analytical inverse-rotation backward pass.
  - **RMSNorm** + **SwiGLU MLP** + **Multi-Head Causal Self-Attention**.
  - Per-layer **KVCache** enabling $O(1)$-per-token autoregressive generation, verified equivalent to full-sequence recomputation to `1e-5`.
  - **AdamW** optimizer with bias correction, decoupled weight decay, and global gradient norm clipping.

## Measured Verification (`pytest -v` & Training Demo)

- `pytest -v`: **4 passed in 5.84s**
  - Exact forward + gradient parity (`atol=1e-5`) vs. `torch.autograd` across tensor ops and a full RoPE + SwiGLU Transformer block.
  - Multi-layer incremental `KVCache` logit parity (`atol=1e-5`) vs. full-sequence forward pass.
  - Lossless BPE encode/decode round-trip (including Unicode emojis).
- `python -m tensor_grad.cli demo --steps 60`:
  - `step=1`: `loss=6.4035 | ppl=603.93`
  - `step=60`: `loss=0.2272 | ppl=1.26`
  - BPE (`vocab_size=300`): compressed `3920` chars -> `2224` tokens, generating `'Rotary position embeddings rotate queries and keys. RMSN'` via KV-cached decoding.

## Quickstart

```bash
pip install numpy torch pytest
pytest -v
python -m tensor_grad.cli demo --steps 60
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the computation graph and Transformer block diagram.
