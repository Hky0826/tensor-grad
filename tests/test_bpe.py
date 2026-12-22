import random
from collections import Counter

import pytest

from tensor_grad import BPETokenizer
from tensor_grad.cli import main

TEXT = "transformer attention rotary embeddings rmsnorm swiglu kv-cache! 🚀 naïve 中文"


def test_roundtrip_and_compression():
    tok = BPETokenizer()
    tok.train(TEXT * 8, target_vocab_size=300)
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode("utf-8"))
    assert tok.decode(tok.encode("unseen text: Ω≈ç")) == "unseen text: Ω≈ç"
    assert tok.encode("") == []


def test_save_and_load(tmp_path):
    tok = BPETokenizer()
    tok.train(TEXT * 8, target_vocab_size=300)
    tok.save(tmp_path / "tok.json")
    loaded = BPETokenizer.load(tmp_path / "tok.json")
    assert loaded.vocab == tok.vocab
    assert loaded.encode(TEXT) == tok.encode(TEXT)


def test_vocab_smaller_than_bytes_is_rejected():
    with pytest.raises(ValueError):
        BPETokenizer().train("abc", target_vocab_size=100)


def test_cli_train_then_generate(tmp_path, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the cat sat on the mat. " * 40, encoding="utf-8")
    model = str(tmp_path / "model.npz")
    args = ["--steps", "3", "--vocab-size", "265", "--d-model", "16", "--n-layers", "1", "--seq-len", "8"]
    assert main(["train", str(corpus), "--out", model, *args]) == 0
    assert main(["generate", model, "--prompt", "the cat", "--max-new-tokens", "4", "--seed", "1"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("the cat")


def test_cli_reports_errors_without_a_traceback(tmp_path, capsys):
    assert main(["generate", str(tmp_path / "missing.npz"), "--prompt", "hi"]) == 1
    assert "error:" in capsys.readouterr().err


def _reference_bpe(text, merges_wanted):
    """Slow, obviously-correct BPE used to check the vectorised implementation."""

    def replace(ids, pair, new_id):
        out, i = [], 0
        while i < len(ids):
            if tuple(ids[i : i + 2]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    ids, merges = list(text.encode("utf-8")), {}
    for new_id in range(256, 256 + merges_wanted):
        counts = Counter(zip(ids, ids[1:]))  # noqa: B905
        if not counts or counts.most_common(1)[0][1] < 2:
            break
        pair = counts.most_common(1)[0][0]
        merges[pair] = new_id
        ids = replace(ids, pair, new_id)
    return merges, ids


@pytest.mark.parametrize("dense_limit", [1 << 22, 0])  # count table, then sorting
@pytest.mark.parametrize("seed", range(5))
def test_matches_reference_implementation(seed, dense_limit, monkeypatch):
    monkeypatch.setattr("tensor_grad.bpe._DENSE_LIMIT", dense_limit)
    # A tiny alphabet produces many ties and runs of one repeated symbol.
    rng = random.Random(seed)
    text = "".join(rng.choice("aaab ") for _ in range(600))
    merges, ids = _reference_bpe(text, 40)
    tok = BPETokenizer()
    tok.train(text, target_vocab_size=296)
    assert tok.merges == merges
    assert tok.encode(text) == ids
    assert tok.decode(ids) == text
