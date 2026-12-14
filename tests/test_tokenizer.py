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
