from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class BPETokenizer:
    """Byte-level Byte-Pair Encoding (BPE) tokenizer trained from scratch.

    Ids 0-255 are raw bytes. Each learned merge adds one id, and merges are applied
    in the order they were learned.
    """

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str, target_vocab_size: int = 320) -> None:
        """Learns merges until `target_vocab_size`, or until no pair occurs twice."""
        if target_vocab_size < 256:
            raise ValueError("target_vocab_size must be >= 256")
        ids = _to_byte_ids(text)
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for new_id in range(256, target_vocab_size):
            if ids.size < 2:
                break
            # Each adjacent pair as one integer, so counting is a single bincount.
            keys = ids[:-1] * new_id + ids[1:]
            counts = np.bincount(keys)
            best = int(np.max(counts))
            if best < 2:
                break
            # Ties go to the pair that appears first in the text.
            first = int(np.argmax(counts[keys] == best))
            pair = (int(ids[first]), int(ids[first + 1]))
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            ids = _replace_pair(ids, pair, new_id)

    def encode(self, text: str) -> list[int]:
        ids = _to_byte_ids(text)
        if not self.merges:
            return ids.tolist()
        size = self.vocab_size
        no_merge = np.iinfo(np.int64).max
        # ranks[a * size + b] is the id that the pair (a, b) merges into.
        ranks = np.full(size * size, no_merge, dtype=np.int64)
        for (a, b), new_id in self.merges.items():
            ranks[a * size + b] = new_id

        while ids.size >= 2:
            candidates = ranks[ids[:-1] * size + ids[1:]]
            first = int(np.argmin(candidates))
            if candidates[first] == no_merge:
                break
            pair = (int(ids[first]), int(ids[first + 1]))
            ids = _replace_pair(ids, pair, int(candidates[first]))
        return ids.tolist()

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        data = {"merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()]}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        tok = cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for a, b, new_id in data["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok


def _to_byte_ids(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)


def _replace_pair(ids: np.ndarray, pair: tuple[int, int], new_id: int) -> np.ndarray:
    """Replaces non-overlapping occurrences of `pair`, scanning left to right."""
    starts = np.flatnonzero((ids[:-1] == pair[0]) & (ids[1:] == pair[1]))
    if pair[0] == pair[1] and starts.size:
        # In a run such as "aaaa" matches overlap; keep every other one within each run.
        new_run = np.concatenate(([True], np.diff(starts) != 1))
        run_start = starts[new_run][np.cumsum(new_run) - 1]
        starts = starts[(starts - run_start) % 2 == 0]
    out = ids.copy()
    out[starts] = new_id
    return np.delete(out, starts + 1)
