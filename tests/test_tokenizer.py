import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from llmengine.tokenizer import BPETokenizer, IncrementalDetokenizer

CORPUS = [
    "The quick brown fox jumps over the lazy dog. 12345 + 67890 = 80235",
    "def add(a, b):\n    return a + b  # adds numbers\n",
    "Hello, world! It's a test: don't panic, we're fine; they'll see.",
    "Unicode: café, naïve, 東京, привет, emoji 😀🚀, tabs\tand   spaces",
    "    indented\n\n\nblank lines\r\nwindows",
    "<|im_start|>user\nhi<|im_end|>\n",
] * 20
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TEXTS = CORPUS[:6] + [
    "",
    " ",
    "   ",
    "a",
    "x" * 300,
    "mixed 日本語 and العربية text",
    "<|im_start|>assistant\nSure!<|im_end|>",
    "<|endoftext|><|endoftext|>",
    "trailing space ",
    "\n\n\n",
    "I'M SHOUTING, DON'T",
    "1234567890123",
    "\u0000 \x1f control",
]


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tk.train_from_iterator(CORPUS, trainer)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tk.save(str(path))
    return tk, BPETokenizer.from_file(path)


@pytest.mark.parametrize("text", TEXTS)
def test_encode_equals_reference(pair, text):
    ref, ours = pair
    assert ours.encode(text) == ref.encode(text).ids


@pytest.mark.parametrize("text", TEXTS)
def test_decode_roundtrip(pair, text):
    ref, ours = pair
    ids = ours.encode(text)
    assert ours.decode(ids) == text
    assert ours.decode(ids) == ref.decode(ids, skip_special_tokens=False)


def test_special_tokens_can_be_disabled(pair):
    _, ours = pair
    ids = ours.encode("<|im_end|>", allow_special=False)
    assert ours.added["<|im_end|>"] not in ids and len(ids) > 1


def test_incremental_detokenizer_never_splits_a_character(pair):
    _, ours = pair
    text = "emoji 😀🚀 and 東京 ok"
    ids = ours.encode(text)
    d = IncrementalDetokenizer(ours)
    pieces = [d.push(i) for i in ids]
    assert all("�" not in p for p in pieces)
    assert "".join(pieces) + d.flush() == text


def test_incremental_detokenizer_recovers_from_invalid_bytes(pair):
    _, ours = pair
    d = IncrementalDetokenizer(ours)
    d.pending = b"\xff\xff\xff\xff"
    assert d.push(ours.encode("a")[0]) == "�"


def test_rejects_unsupported_models():
    with pytest.raises(ValueError, match="unsupported"):
        BPETokenizer.from_json({"model": {"type": "Unigram"}})


def test_ids_outside_the_vocabulary_decode_to_nothing(pair):
    _, ours = pair
    assert ours.token_bytes(10**6) == b""
    d = IncrementalDetokenizer(ours)
    assert d.push(10**6) == "" and d.flush() == ""
    assert ours.decode([ours.encode("a")[0], 10**6]) == "a"


def _bpe_reference(tok, word):
    """The original rescanning implementation, kept as an oracle for the heap version."""
    parts = list(word)
    while len(parts) > 1:
        best = best_rank = None
        for i in range(len(parts) - 1):
            r = tok.ranks.get((parts[i], parts[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best, best_rank = i, r
        if best is None:
            break
        parts[best : best + 2] = [parts[best] + parts[best + 1]]
    return [tok.vocab[p] for p in parts]


def test_heap_bpe_equals_the_rescanning_version_on_random_words(pair):
    import random

    _, ours = pair
    rng = random.Random(0)
    alphabet = [ours.b2u[b] for b in b"abcdeh o.,!12\n"]
    for _ in range(1500):
        word = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40)))
        ours._cache.clear()
        assert ours._bpe(word) == _bpe_reference(ours, word), word


def test_long_words_are_fast(pair):
    """Finding 2 of review 1: encoding must not be quadratic in the length of a word."""
    import time

    ref, ours = pair
    for text in ("he" * 20000, "a" * 40000, "the " * 10000):
        t0 = time.perf_counter()
        ids = ours.encode(text)
        assert time.perf_counter() - t0 < 2.0
        assert ids == ref.encode(text).ids


def test_max_token_bytes_bounds_the_token_count(pair):
    _, ours = pair
    m = ours.max_token_bytes
    assert m >= 1
    for text in ("The quick brown fox", "東京 😀 " * 5, "x" * 100):
        assert len(ours.encode(text)) >= len(text.encode("utf-8")) / m - 1e-9


@pytest.fixture(scope="module")
def digits_pair(tmp_path_factory):
    """SmolLM2 layout: Digits(individual_digits) then ByteLevel with its regex."""
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tk.train_from_iterator(CORPUS, trainer)
    path = tmp_path_factory.mktemp("tokd") / "tokenizer.json"
    tk.save(str(path))
    return tk, BPETokenizer.from_file(path)


@pytest.mark.parametrize("text", TEXTS + ["a1b22 c 333.5", " 42", "x²y ½ 9", "v1.2.3-rc4"])
def test_digits_pre_tokenizer_equals_reference(digits_pair, text):
    ref, ours = digits_pair
    assert ours.encode(text) == ref.encode(text).ids
    assert ours.decode(ours.encode(text)) == text


def test_digits_without_individual_flag_is_rejected():
    import json

    d = {
        "model": {"type": "BPE", "vocab": {}, "merges": []},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [{"type": "Digits", "individual_digits": False}],
        },
    }
    with pytest.raises(ValueError, match="individual_digits"):
        BPETokenizer.from_json(json.loads(json.dumps(d)))
