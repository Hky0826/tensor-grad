"""Pretrained loading, compared with the Hugging Face libraries on small models built here."""

import json

import numpy as np
import pytest

from tensor_grad import KVCache, load_llama, no_grad
from tensor_grad.cli import main
from tensor_grad.pretrained import PretrainedTokenizer, read_safetensors

TEXTS = [
    "Hello world, it's a test; they'll say 1234 + 56.5!",
    "  leading, double  spaces and trailing   ",
    "tabs\tand\nnew\n\n  lines \r\n",
    "naïve café 中文字 🚀🔥 Ω≈ç √∫ x² Ⅻ ١٢٣",
    "don't DON'T 'sup ''s _under_score__ a\u00a0b\u3000c",
    "def f(x):\n    return x[1:-1] ^ ~x \\ \"q\"",
    "<|end|>special<|end|> <|end|>",
    " ",
    "",
]
CORPUS = [t for t in TEXTS if "<|end|>" not in t] * 5 + ["the cat sat on the mat and the other cat"] * 20


def save_tiny_llama(folder, dtype="float32", **options):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    settings = {
        "vocab_size": 300,
        "hidden_size": 48,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 50000.0,
    } | options
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**settings))
    model = model.to(getattr(torch, dtype))
    model.save_pretrained(folder)
    return model.float()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"num_key_value_heads": 6},
        {"num_key_value_heads": 1, "tie_word_embeddings": True},
        {"dtype": "bfloat16"},
        {"dtype": "float16"},
    ],
    ids=["grouped", "one_kv_head_per_query", "tied_multi_query", "bfloat16", "float16"],
)
def test_logits_match_transformers(tmp_path, options):
    reference = save_tiny_llama(tmp_path, **options)
    torch = pytest.importorskip("torch")
    model = load_llama(tmp_path)
    tokens = np.random.default_rng(0).integers(0, 300, size=(2, 40))
    with torch.no_grad():
        expected = reference(torch.tensor(tokens)).logits.numpy()
    with no_grad():
        np.testing.assert_allclose(model.forward(tokens).data, expected, atol=1e-5, rtol=0)
        cache = KVCache(model.cfg.n_layers)
        model.forward(tokens[:, :30], kv_cache=cache)
        for t in range(30, 40):
            step = model.forward(tokens[:, t : t + 1], kv_cache=cache)
            np.testing.assert_allclose(step.data[:, 0], expected[:, t], atol=1e-5, rtol=0)


def test_reads_sharded_weights(tmp_path):
    save_tiny_llama(tmp_path / "one")
    whole = load_llama(tmp_path / "one")
    save_file = pytest.importorskip("safetensors.numpy").save_file
    weights = {k: np.array(v) for k, v in read_safetensors(tmp_path / "one/model.safetensors").items()}
    names = sorted(weights)
    (tmp_path / "two").mkdir()
    (tmp_path / "two/config.json").write_bytes((tmp_path / "one/config.json").read_bytes())
    save_file({n: weights[n] for n in names[:7]}, tmp_path / "two/model-00001-of-00002.safetensors")
    save_file({n: weights[n] for n in names[7:]}, tmp_path / "two/model-00002-of-00002.safetensors")
    for a, b in zip(whole.parameters(), load_llama(tmp_path / "two").parameters(), strict=True):
        np.testing.assert_array_equal(a.data, b.data)


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "gpt2"},
        {"rope_parameters": {"rope_type": "llama3", "rope_theta": 1.0}},
        {"attention_bias": True},
        {"hidden_act": "gelu"},
        {"head_dim": 32},
    ],
)
def test_unsupported_models_are_refused(tmp_path, change):
    save_tiny_llama(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps(config | change))
    with pytest.raises(ValueError, match="support"):
        load_llama(tmp_path)


def byte_level_tokenizer(split_digits):
    tk = pytest.importorskip("tokenizers")
    tok = tk.Tokenizer(tk.models.BPE())
    byte_level = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.pre_tokenizer = (
        tk.pre_tokenizers.Sequence([tk.pre_tokenizers.Digits(individual_digits=True), byte_level])
        if split_digits
        else byte_level
    )
    tok.decoder = tk.decoders.ByteLevel()
    alphabet = tk.pre_tokenizers.ByteLevel.alphabet()
    tok.train_from_iterator(
        CORPUS, tk.trainers.BpeTrainer(vocab_size=400, special_tokens=["<|end|>"], initial_alphabet=alphabet)
    )
    return tok


def sentencepiece_tokenizer():
    tk = pytest.importorskip("tokenizers")
    trained = tk.Tokenizer(tk.models.BPE())
    trained.normalizer = tk.normalizers.Sequence(
        [tk.normalizers.Prepend("▁"), tk.normalizers.Replace(" ", "▁")]
    )
    trained.train_from_iterator(CORPUS[-20:], tk.trainers.BpeTrainer(vocab_size=60))
    spec = json.loads(trained.to_str())
    # Llama 2's layout: special tokens, then the 256 byte tokens, then the learned pieces.
    names = ["<unk>", "<s>", "<|end|>", *(f"<0x{b:02X}>" for b in range(256)), *spec["model"]["vocab"]]
    spec["model"] |= {
        "vocab": {name: i for i, name in enumerate(names)},
        "byte_fallback": True,
        "fuse_unk": True,
        "unk_token": "<unk>",
    }
    tok = tk.Tokenizer.from_str(json.dumps(spec))
    tok.add_special_tokens(["<unk>", "<s>", "<|end|>"])
    tok.post_processor = tk.processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    d = tk.decoders
    tok.decoder = d.Sequence([d.Replace("▁", " "), d.ByteFallback(), d.Fuse(), d.Strip(" ", 1, 0)])
    return tok


@pytest.mark.parametrize("kind", ["byte_level", "byte_level_digits", "sentencepiece"])
@pytest.mark.parametrize("text", TEXTS)
def test_tokenizer_matches_hugging_face(kind, text):
    reference = sentencepiece_tokenizer() if kind == "sentencepiece" else byte_level_tokenizer(
        split_digits=kind.endswith("digits")
    )
    tok = PretrainedTokenizer(json.loads(reference.to_str()))
    ids = tok.encode(text)
    assert ids == reference.encode(text).ids
    assert tok.decode(ids) == reference.decode(ids)
    if kind != "sentencepiece":
        assert tok.decode(ids, skip_special=False) == text


def test_cli_generates_from_a_model_folder(tmp_path, capsys):
    save_tiny_llama(tmp_path, vocab_size=400)
    byte_level_tokenizer(split_digits=False).save(str(tmp_path / "tokenizer.json"))
    assert main(["generate", str(tmp_path), "--prompt", "the cat", "--max-new-tokens", "5"]) == 0
    assert capsys.readouterr().out.startswith("the cat")
