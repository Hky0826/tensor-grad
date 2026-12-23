"""Loads pretrained Llama-architecture models in the Hugging Face file layout.

A model folder holds `config.json`, `tokenizer.json` and one or more `.safetensors`
files. All three are plain formats, so NumPy and the standard library are enough.
"""

from __future__ import annotations

import json
import re
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unicodedata import category

import numpy as np

from tensor_grad.transformer import MiniLlama, TransformerConfig

# ----- weights -----


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Reads a `.safetensors` file: a JSON header followed by raw array bytes.

    Arrays are memory-mapped, so nothing is read from disk until it is used.
    """
    with open(path, "rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_size))
    header.pop("__metadata__", None)
    data_start = 8 + header_size
    raw = np.memmap(path, dtype=np.uint8, mode="r")

    tensors = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        chunk = raw[data_start + start : data_start + end]
        tensors[name] = _to_float_array(chunk, info["dtype"]).reshape(info["shape"])
    return tensors


def _to_float_array(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return raw.view("<f4")
    if dtype == "F16":
        return raw.view("<f2")
    if dtype == "BF16":
        # bfloat16 is the upper half of a float32.
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"unsupported weight type {dtype}; expected F32, F16 or BF16")


def _read_config(folder: Path) -> TransformerConfig:
    raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") != "llama":
        raise ValueError(f"only Llama-architecture models are supported, not {raw.get('model_type')!r}")
    # Newer configs keep every RoPE setting in one place.
    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise ValueError(f"RoPE scaling ({rope_type!r}) is not supported")
    if raw.get("attention_bias") or raw.get("mlp_bias"):
        raise ValueError("models with bias terms are not supported")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError(f"activation {raw['hidden_act']!r} is not supported")
    d_model, n_heads = raw["hidden_size"], raw["num_attention_heads"]
    if (raw.get("head_dim") or d_model // n_heads) != d_model // n_heads:
        raise ValueError("a head_dim other than hidden_size / num_attention_heads is not supported")
    return TransformerConfig(
        vocab_size=raw["vocab_size"],
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=raw.get("num_key_value_heads"),
        n_layers=raw["num_hidden_layers"],
        d_ff=raw["intermediate_size"],
        max_seq_len=raw["max_position_embeddings"],
        rope_theta=rope.get("rope_theta", raw.get("rope_theta", 10000.0)),
        norm_eps=raw["rms_norm_eps"],
        tie_embeddings=raw.get("tie_word_embeddings", False),
    )


def _interleave_rope(weight: np.ndarray, n_heads: int) -> np.ndarray:
    """Reorders a query or key projection for our RoPE.

    Hugging Face rotates dimension i together with i + head_dim / 2. We rotate
    neighbours (2i, 2i + 1), as in the paper, so the rows of each head are re-paired.
    """
    rows, cols = weight.shape
    return weight.reshape(n_heads, 2, -1, cols).swapaxes(1, 2).reshape(rows, cols)


def load_llama(folder: str | Path) -> MiniLlama:
    """Builds a `MiniLlama` from a folder with `config.json` and `.safetensors` weights."""
    folder = Path(folder)
    cfg = _read_config(folder)
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {folder}")
    weights: dict[str, np.ndarray] = {}
    for file in files:
        weights.update(read_safetensors(file))

    model = MiniLlama(cfg, seed=None)

    def copy(target: Any, name: str, convert: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        if name not in weights:
            raise ValueError(f"weight {name!r} is missing")
        value = weights[name]
        if convert is not None:
            value = convert(value)
        # PyTorch's Linear stores (out, in) and computes x @ W.T; we store (in, out).
        value = value.T if value.ndim == 2 and target is not model.tok_emb else value
        if value.shape != target.shape:
            raise ValueError(f"weight {name!r} has shape {value.shape}, expected {target.shape}")
        target.data[...] = value

    copy(model.tok_emb, "model.embed_tokens.weight")
    for i, block in enumerate(model.blocks):
        prefix = f"model.layers.{i}."
        attn, mlp = block.attn, block.mlp
        copy(block.norm1_w, prefix + "input_layernorm.weight")
        copy(attn.wq, prefix + "self_attn.q_proj.weight", partial(_interleave_rope, n_heads=cfg.n_heads))
        copy(attn.wk, prefix + "self_attn.k_proj.weight", partial(_interleave_rope, n_heads=attn.n_kv_heads))
        copy(attn.wv, prefix + "self_attn.v_proj.weight")
        copy(attn.wo, prefix + "self_attn.o_proj.weight")
        copy(block.norm2_w, prefix + "post_attention_layernorm.weight")
        copy(mlp.w_gate, prefix + "mlp.gate_proj.weight")
        copy(mlp.w_up, prefix + "mlp.up_proj.weight")
        copy(mlp.w_down, prefix + "mlp.down_proj.weight")
    copy(model.final_norm_w, "model.norm.weight")
    if model.lm_head is not None:
        copy(model.lm_head, "lm_head.weight")
    return model


# ----- tokenizer -----


def _byte_alphabet() -> dict[int, str]:
    """GPT-2's printable stand-in for each byte, used in byte-level vocabularies."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), 256)]
    alphabet = {b: chr(b) for b in printable}
    for b in range(256):
        if b not in alphabet:
            alphabet[b] = chr(256 + len(alphabet) - len(printable))
    return alphabet


_BYTE_TO_CHAR = _byte_alphabet()
_CHAR_TO_BYTE = {c: b for b, c in _BYTE_TO_CHAR.items()}


def _split_words(text: str, split_digits: bool) -> list[str]:
    """GPT-2's pre-tokenizer: words, numbers and punctuation, each with one leading space.

    The original pattern needs Unicode classes such as `\\p{L}`, which `re` lacks, so the
    classes are spelled out with the characters that occur in `text`.
    """
    chars = set(text)
    letters = {c for c in chars if category(c).startswith("L")}
    numbers = {c for c in chars if category(c).startswith("N")}
    # str.isspace() also counts four control characters that Unicode does not.
    spaces = {c for c in chars if c.isspace() and c not in "\x1c\x1d\x1e\x1f"}

    def one_of(group: set[str]) -> str:
        return f"[{re.escape(''.join(sorted(group)))}]" if group else r"[^\s\S]"

    letter, number, space = one_of(letters), one_of(numbers), one_of(spaces)
    other = one_of(chars - letters - numbers - spaces)
    pattern = (
        rf"'(?:s|t|re|ve|m|ll|d)| ?{letter}+| ?{number}+| ?{other}+"
        rf"|{space}+(?!{one_of(chars - spaces)})|{space}+"
    )
    if not split_digits:
        return re.findall(pattern, text)
    # Each digit is cut out first, and the text between digits is split on its own.
    pieces = re.split(f"({number})", text)
    return [word for piece in pieces for word in re.findall(pattern, piece)]


class PretrainedTokenizer:
    """The BPE tokenizer described by a Hugging Face `tokenizer.json`.

    Two layouts cover the common Llama-style models:

    - byte-level, as in GPT-2 and SmolLM: text becomes bytes, then merges apply per word
    - SentencePiece-style, as in Llama 2 and TinyLlama: spaces become `▁`, merges apply to
      the whole text, and characters outside the vocabulary fall back to `<0x..>` bytes
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        model = spec["model"]
        if model.get("type", "BPE") != "BPE":
            raise ValueError(f"only BPE tokenizers are supported, not {model['type']!r}")
        self.vocab: dict[str, int] = dict(model["vocab"])
        pairs = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        self.ranks = {pair: rank for rank, pair in enumerate(pairs)}

        self.special = {t["content"]: t["id"] for t in spec.get("added_tokens", [])}
        longest_first = sorted(self.special, key=len, reverse=True)
        self._special_pattern = re.compile("|".join(map(re.escape, longest_first)) or r"[^\s\S]")
        self._id_to_token = {i: t for t, i in self.vocab.items()} | {i: t for t, i in self.special.items()}

        self._read_pre_tokenizer(spec.get("pre_tokenizer"))
        if not self.byte_level:
            self._check_sentencepiece(spec, model)
        self.prefix_ids = self._read_prefix(spec.get("post_processor"))
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def load(cls, path: str | Path) -> PretrainedTokenizer:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _read_pre_tokenizer(self, spec: dict[str, Any] | None) -> None:
        steps = [] if spec is None else spec.get("pretokenizers", [spec])
        self.byte_level = bool(steps)
        self.split_digits = False
        for step in steps:
            if step["type"] == "Digits" and step["individual_digits"]:
                self.split_digits = True
            elif step["type"] != "ByteLevel" or step["add_prefix_space"] or not step.get("use_regex", True):
                raise ValueError(f"unsupported pre-tokenizer step {step}")

    @staticmethod
    def _check_sentencepiece(spec: dict[str, Any], model: dict[str, Any]) -> None:
        normalizer = spec.get("normalizer") or {}
        steps = [
            (s["type"], s.get("prepend") or s.get("content")) for s in normalizer.get("normalizers", [])
        ]
        if steps != [("Prepend", "▁"), ("Replace", "▁")] or not model.get("byte_fallback"):
            raise ValueError("unsupported tokenizer: neither byte-level nor SentencePiece-style BPE")

    def _read_prefix(self, spec: dict[str, Any] | None) -> list[int]:
        """Ids that go before every text, such as Llama 2's `<s>`."""
        if spec is None or spec["type"] != "TemplateProcessing":
            return []
        prefix = []
        for item in spec["single"]:
            if "SpecialToken" not in item:
                break
            prefix.append(self.special[item["SpecialToken"]["id"]])
        return prefix

    def encode(self, text: str) -> list[int]:
        ids = list(self.prefix_ids)
        position = 0
        for match in self._special_pattern.finditer(text):
            ids += self._encode_plain(text[position : match.start()])
            ids.append(self.special[match.group()])
            position = match.end()
        return ids + self._encode_plain(text[position:])

    def _encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        if not self.byte_level:
            return self._encode_word("▁" + text.replace(" ", "▁"))
        ids = []
        for word in _split_words(text, self.split_digits):
            if word not in self._cache:
                as_bytes = "".join(_BYTE_TO_CHAR[b] for b in word.encode("utf-8"))
                self._cache[word] = self._encode_word(as_bytes)
            ids += self._cache[word]
        return ids

    def _encode_word(self, word: str) -> list[int]:
        parts = list(word)
        while len(parts) > 1:
            best = min(zip(parts, parts[1:]), key=lambda p: self.ranks.get(p, len(self.ranks)))  # noqa: B905
            if best not in self.ranks:
                break
            merged, i = [], 0
            while i < len(parts):
                if tuple(parts[i : i + 2]) == best:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        ids = []
        for part in parts:
            if part in self.vocab:
                ids.append(self.vocab[part])
            else:
                ids += [self.vocab[f"<0x{b:02X}>"] for b in part.encode("utf-8")]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        raw = bytearray()
        for i in ids:
            token = self._id_to_token.get(i, "")
            if token in self.special:
                raw += b"" if skip_special else token.encode("utf-8")
            elif self.byte_level:
                raw += bytes(_CHAR_TO_BYTE[c] for c in token)
            elif re.fullmatch(r"<0x[0-9A-F]{2}>", token):
                raw.append(int(token[3:5], 16))
            else:
                raw += token.replace("▁", " ").encode("utf-8")
        text = raw.decode("utf-8", errors="replace")
        return text if self.byte_level else text.removeprefix(" ")


# ----- download -----


def download(repo: str, folder: str | Path, base_url: str = "https://huggingface.co") -> Iterator[str]:
    """Downloads a public model such as `HuggingFaceTB/SmolLM2-135M`, yielding each file name.

    Files that are already in `folder` are kept.
    """
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError(f"expected a model name like 'owner/model', got {repo!r}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(name: str) -> None:
        target = folder / name
        if target.exists():
            return
        # Written under another name first, so an interrupted download is not mistaken for a file.
        partial_file = folder / (name + ".part")
        with urllib.request.urlopen(f"{base_url}/{repo}/resolve/main/{name}") as response:
            with open(partial_file, "wb") as f:
                shutil.copyfileobj(response, f)
        partial_file.replace(target)

    for name in ("config.json", "tokenizer.json"):
        yield name
        fetch(name)
    index = "model.safetensors.index.json"
    try:
        fetch(index)
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise
        shards = {"model.safetensors"}  # small models are a single file
    else:
        shards = set(json.loads((folder / index).read_text(encoding="utf-8"))["weight_map"].values())
    for name in sorted(shards):
        if not re.fullmatch(r"[\w.-]+\.safetensors", name):
            raise ValueError(f"unexpected weight file name {name!r}")
        yield name
        fetch(name)
