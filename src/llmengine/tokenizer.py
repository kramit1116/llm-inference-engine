"""Byte-level BPE tokenizer that reads a Hugging Face ``tokenizer.json``.

Supports the GPT-2 / Llama-3 / SmolLM2 style: a regex pre-tokenizer, byte-to-unicode mapping, BPE merges
and added (special) tokens that are matched before anything else. Anything else raises, because a
tokenizer that quietly differs from the reference is worse than one that refuses to load.
"""

from __future__ import annotations

import heapq
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import regex

GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible map from every byte to a printable unicode character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        added_tokens: dict[str, int],
        pattern: str = GPT2_PATTERN,
        individual_digits: bool = False,
    ) -> None:
        self.vocab = vocab
        self.inv_vocab = {i: t for t, i in vocab.items()}
        for tok, i in added_tokens.items():
            self.inv_vocab[i] = tok
        self.added = added_tokens
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.pattern = regex.compile(pattern)
        # SmolLM2: a Digits pre-tokenizer runs before the regex and makes every digit its own piece.
        self.individual_digits = individual_digits
        self._digit_split = regex.compile(r"\p{N}|[^\p{N}]+")
        self.special_re = (
            regex.compile(
                "(" + "|".join(regex.escape(t) for t in sorted(added_tokens, key=len, reverse=True)) + ")"
            )
            if added_tokens
            else None
        )
        self.b2u = bytes_to_unicode()
        self.u2b = {u: b for b, u in self.b2u.items()}
        self._cache: dict[str, list[int]] = {}
        self._max_token_bytes = 0

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_file(cls, path: str | Path) -> BPETokenizer:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> BPETokenizer:
        model = d["model"]
        if model.get("type") != "BPE":
            raise ValueError(f"unsupported tokenizer model {model.get('type')!r}")
        if d.get("normalizer"):
            raise ValueError("tokenizers with a normalizer are not supported")
        if (
            model.get("byte_fallback")
            or model.get("continuing_subword_prefix")
            or model.get("end_of_word_suffix")
        ):
            raise ValueError("this BPE variant is not supported")
        pattern, digits = _find_pattern(d.get("pre_tokenizer"))
        merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        added = {t["content"]: t["id"] for t in d.get("added_tokens", [])}
        vocab = {t: i for t, i in model["vocab"].items()}
        return cls(vocab, merges, added, pattern, digits)  # type: ignore[arg-type]

    @property
    def vocab_size(self) -> int:
        return max(self.inv_vocab) + 1

    # ----------------------------------------------------------------- encode
    def _bpe(self, word: str) -> list[int]:
        """Merge the characters of one pre-tokenized word: lowest-rank pair first, leftmost on ties.

        A heap of candidate pairs over a linked list of symbols makes this O(n log n); rescanning every pair
        after each merge is O(n^2) and let one long word stall the server.
        """
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        sym = list(word)
        n = len(sym)
        if n > 1:
            nxt = list(range(1, n + 1))
            nxt[-1] = -1
            prv = list(range(-1, n - 1))
            alive = [True] * n
            heap: list[tuple[int, int, str, str]] = []
            ranks = self.ranks

            def push(i: int) -> None:
                j = nxt[i]
                if j != -1:
                    r = ranks.get((sym[i], sym[j]))
                    if r is not None:
                        heapq.heappush(heap, (r, i, sym[i], sym[j]))

            for i in range(n - 1):
                push(i)
            while heap:
                _, i, a, b = heapq.heappop(heap)
                j = nxt[i]
                if not alive[i] or j == -1 or not alive[j] or sym[i] != a or sym[j] != b:
                    continue  # stale entry: one of the two symbols has changed since it was pushed
                sym[i] = a + b
                alive[j] = False
                nxt[i] = nxt[j]
                if nxt[j] != -1:
                    prv[nxt[j]] = i
                if prv[i] != -1:
                    push(prv[i])
                push(i)
            parts, i = [], 0
            while i != -1:
                parts.append(sym[i])
                i = nxt[i]
        else:
            parts = sym
        ids = [self.vocab[p] for p in parts]
        if len(self._cache) < 100_000:
            self._cache[word] = ids
        return ids

    @property
    def max_token_bytes(self) -> int:
        """Longest token in bytes. A text of n characters needs at least n / this many tokens."""
        if self._max_token_bytes == 0:
            lens = [len(self.token_bytes(i)) for i in self.inv_vocab]
            self._max_token_bytes = max(lens + [1])
        return self._max_token_bytes

    def _pieces(self, chunk: str) -> list[str]:
        if not self.individual_digits:
            return self.pattern.findall(chunk)
        out: list[str] = []
        for seg in self._digit_split.findall(chunk):
            if len(seg) == 1 and seg.isnumeric():
                out.append(seg)
            else:
                out.extend(self.pattern.findall(seg))
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        out: list[int] = []
        chunks = self.special_re.split(text) if (self.special_re and allow_special) else [text]
        for chunk in chunks:
            if not chunk:
                continue
            if allow_special and chunk in self.added:
                out.append(self.added[chunk])
                continue
            for piece in self._pieces(chunk):
                word = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                out.extend(self._bpe(word))
        return out

    # ----------------------------------------------------------------- decode
    def token_bytes(self, token_id: int) -> bytes:
        tok = self.inv_vocab.get(token_id)
        if tok is None:  # ids the model can output but the tokenizer does not define (padded embedding rows)
            return b""
        if tok in self.added:
            return tok.encode("utf-8")
        return bytes(self.u2b[c] for c in tok)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")


def _find_pattern(pre: dict[str, Any] | None) -> tuple[str, bool]:
    """Pull the split regex (and whether digits are split one by one) out of the pre_tokenizer description."""
    if pre is None:
        raise ValueError("a pre_tokenizer is required")
    kind = pre.get("type")
    if kind == "ByteLevel":
        if not pre.get("use_regex", True):
            raise ValueError("ByteLevel without regex is not supported")
        if pre.get("add_prefix_space"):
            raise ValueError("add_prefix_space is not supported")
        return GPT2_PATTERN, False
    if kind == "Sequence":
        pattern = None
        digits = False
        for sub in pre["pretokenizers"]:
            if sub["type"] == "Split":
                if sub.get("behavior") != "Isolated" or sub.get("invert"):
                    raise ValueError("only Isolated, non-inverted Split is supported")
                pattern = sub["pattern"]["Regex"]
            elif sub["type"] == "Digits":
                if not sub.get("individual_digits"):
                    raise ValueError("Digits without individual_digits is not supported")
                digits = True
            elif sub["type"] == "ByteLevel":
                if sub.get("add_prefix_space"):
                    raise ValueError("unsupported ByteLevel options inside Sequence")
                if sub.get("use_regex", False):
                    pattern = pattern or GPT2_PATTERN
            else:
                raise ValueError(f"unsupported pre-tokenizer {sub['type']!r}")
        if pattern is None:
            raise ValueError("no Split pattern found")
        return pattern, digits
    raise ValueError(f"unsupported pre-tokenizer {kind!r}")


class IncrementalDetokenizer:
    """Turns a stream of token ids into text without ever emitting half a UTF-8 character."""

    def __init__(self, tok: BPETokenizer) -> None:
        self.tok = tok
        self.pending = b""

    def push(self, token_id: int) -> str:
        self.pending += self.tok.token_bytes(token_id)
        # Emit the longest prefix that is valid UTF-8; keep an incomplete tail for later.
        for cut in range(len(self.pending), max(len(self.pending) - 4, -1), -1):
            try:
                text = self.pending[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.pending = self.pending[cut:]
            return text
        if len(self.pending) >= 4:  # cannot be an incomplete character: genuinely invalid bytes
            self.pending = self.pending[1:]
            return "\ufffd"
        return ""

    def flush(self) -> str:
        text = self.pending.decode("utf-8", errors="replace")
        self.pending = b""
        return text
