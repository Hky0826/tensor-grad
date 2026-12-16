from __future__ import annotations

import argparse
import sys

import numpy as np

from tensor_grad.bpe import BPETokenizer
from tensor_grad.tensor import cross_entropy
from tensor_grad.transformer import AdamW, MiniLlama, TransformerConfig


SAMPLE_CORPUS = (
    "Attention is all you need. Rotary position embeddings rotate queries and keys. "
    "RMSNorm stabilizes transformer residuals. SwiGLU gates feed-forward activations. "
    "KV caching accelerates autoregressive decoding by reusing past key and value states. "
) * 16


def run_train_demo(steps: int = 60) -> int:
    tok = BPETokenizer()
    tok.train(SAMPLE_CORPUS, target_vocab_size=300)
    ids = tok.encode(SAMPLE_CORPUS)

    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff=96,
        max_seq_len=64,
    )
    model = MiniLlama(cfg, seed=7)
    opt = AdamW(model.parameters(), lr=8e-3, weight_decay=0.01)

    seq_len = 24
    batch_size = 4
    rng = np.random.default_rng(7)
    losses: list[float] = []

    for step in range(1, steps + 1):
        starts = rng.integers(0, len(ids) - seq_len - 1, size=batch_size)
        x_batch = np.array([ids[s : s + seq_len] for s in starts], dtype=np.int64)
        y_batch = np.array([ids[s + 1 : s + 1 + seq_len] for s in starts], dtype=np.int64)

        model.zero_grad()
        logits = model.forward(x_batch)
        loss = cross_entropy(logits, y_batch)
        loss.backward()
        opt.step(clip_grad_norm=1.0)
        losses.append(float(loss.data))
        if step in {1, 20, 40, steps}:
            print(f"step={step:3d} | loss={losses[-1]:.4f} | ppl={np.exp(losses[-1]):.2f}")

    prompt = "Rotary position embeddings"
    prompt_ids = tok.encode(prompt)
    gen_ids = model.generate(prompt_ids, max_new_tokens=16)
    print(f"BPE vocab_size={tok.vocab_size} | Compression={len(SAMPLE_CORPUS)} chars -> {len(ids)} tokens")
    print(f"Generated: {tok.decode(gen_ids)!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tensor-grad")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_demo = sub.add_parser("demo", help="Train BPE + MiniLlama from scratch on NumPy autograd")
    p_demo.add_argument("--steps", type=int, default=60)
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_train_demo(steps=args.steps)
    return 1


if __name__ == "__main__":
    sys.exit(main())
