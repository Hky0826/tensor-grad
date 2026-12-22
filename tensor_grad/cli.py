from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from tensor_grad.bpe import BPETokenizer
from tensor_grad.tensor import cross_entropy
from tensor_grad.transformer import AdamW, MiniLlama, TransformerConfig

SAMPLE_CORPUS = (
    "Attention is all you need. Rotary position embeddings rotate queries and keys. "
    "RMSNorm stabilizes transformer residuals. SwiGLU gates feed-forward activations. "
    "KV caching accelerates autoregressive decoding by reusing past key and value states. "
) * 16


def fit(
    model: MiniLlama,
    ids: list[int],
    steps: int,
    seq_len: int,
    batch_size: int,
    lr: float,
    seed: int = 7,
    log_every: int = 20,
) -> list[float]:
    """Trains `model` on random windows of `ids` and returns the loss at each step."""
    if len(ids) <= seq_len + 1:
        raise ValueError(f"need more than {seq_len + 1} tokens to train, got {len(ids)}")
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    data = np.asarray(ids, dtype=np.int64)
    rng = np.random.default_rng(seed)
    losses: list[float] = []

    for step in range(1, steps + 1):
        starts = rng.integers(0, len(data) - seq_len, size=batch_size)
        x = np.stack([data[s : s + seq_len] for s in starts])
        y = np.stack([data[s + 1 : s + seq_len + 1] for s in starts])

        model.zero_grad()
        loss = cross_entropy(model.forward(x), y)
        loss.backward()
        opt.step(clip_grad_norm=1.0)
        losses.append(loss.item())
        if step == 1 or step % log_every == 0 or step == steps:
            print(f"step={step:4d} | loss={losses[-1]:.4f} | ppl={np.exp(losses[-1]):.2f}")
    return losses


def run_train_demo(steps: int = 60) -> int:
    tok = BPETokenizer()
    tok.train(SAMPLE_CORPUS, target_vocab_size=300)
    ids = tok.encode(SAMPLE_CORPUS)

    cfg = TransformerConfig(
        vocab_size=tok.vocab_size, d_model=48, n_heads=4, n_layers=2, d_ff=96, max_seq_len=64
    )
    model = MiniLlama(cfg, seed=7)
    fit(model, ids, steps=steps, seq_len=24, batch_size=4, lr=8e-3)

    gen_ids = model.generate(tok.encode("Rotary position embeddings"), max_new_tokens=16)
    print(
        f"BPE vocab_size={tok.vocab_size} | "
        f"Compression={len(SAMPLE_CORPUS)} chars -> {len(ids)} tokens"
    )
    print(f"Generated: {tok.decode(gen_ids)!r}")
    return 0


def _tokenizer_path(model_path: Path) -> Path:
    return model_path.with_suffix(".tokenizer.json")


def run_train(args: argparse.Namespace) -> int:
    text = Path(args.file).read_text(encoding="utf-8")
    tok = BPETokenizer()
    tok.train(text, target_vocab_size=args.vocab_size)
    ids = tok.encode(text)
    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_model * 2,
        max_seq_len=max(args.seq_len, 256),
    )
    model = MiniLlama(cfg, seed=args.seed)
    n_params = sum(p.data.size for p in model.parameters())
    print(f"{len(ids)} tokens | vocab={tok.vocab_size} | {n_params:,} parameters")
    fit(
        model,
        ids,
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        log_every=max(args.steps // 20, 1),
    )
    out = Path(args.out)
    model.save(out)
    tok.save(_tokenizer_path(out))
    print(f"Saved {out} and {_tokenizer_path(out)}")
    return 0


def run_generate(args: argparse.Namespace) -> int:
    path = Path(args.model)
    model = MiniLlama.load(path)
    tok = BPETokenizer.load(_tokenizer_path(path))
    ids = model.generate(
        tok.encode(args.prompt),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(tok.decode(ids))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tensor-grad")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="train on a built-in sample text (a few seconds)")
    p_demo.add_argument("--steps", type=int, default=60)

    p_train = sub.add_parser("train", help="train on your own UTF-8 text file")
    p_train.add_argument("file")
    p_train.add_argument("--out", default="model.npz")
    p_train.add_argument("--steps", type=int, default=500)
    p_train.add_argument("--vocab-size", type=int, default=512)
    p_train.add_argument("--d-model", type=int, default=64)
    p_train.add_argument("--n-heads", type=int, default=4)
    p_train.add_argument("--n-layers", type=int, default=2)
    p_train.add_argument("--seq-len", type=int, default=32)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--lr", type=float, default=3e-3)
    p_train.add_argument("--seed", type=int, default=7)

    p_gen = sub.add_parser("generate", help="continue a prompt with a trained model")
    p_gen.add_argument("model", nargs="?", default="model.npz")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=64)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--seed", type=int, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_train_demo(steps=args.steps)
    try:
        return run_train(args) if args.cmd == "train" else run_generate(args)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
