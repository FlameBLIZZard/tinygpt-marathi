import pytest

from tinygpt.bpe import EOT, BPETokenizer

MARATHI = "मराठी ही महाराष्ट्राची राजभाषा आहे. मराठी भाषा सुमारे ८ कोटी लोक बोलतात."
SAMPLES = [
    MARATHI,
    "Hello, world! 123 abc",
    "emoji 🙂 and spaces   and\ttabs\nnew line",
    "मिश्र text with English आणि मराठी 2026",
    "",
]


@pytest.fixture(scope="module")
def tok():
    corpus = [MARATHI * 20, "Hello world, hello tokenizer. " * 20]
    return BPETokenizer.train(corpus, vocab_size=400)


@pytest.mark.parametrize("text", SAMPLES)
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_untrained_tokenizer_is_plain_bytes():
    t = BPETokenizer()
    assert t.encode("ab") == [97, 98]
    assert t.vocab_size == 257


def test_merges_shrink_marathi(tok):
    assert len(tok.encode(MARATHI)) < len(MARATHI.encode("utf-8")) / 2


def test_first_merge_is_most_frequent_pair():
    t = BPETokenizer.train(["aaab aaab aaab"], vocab_size=258)
    assert t.merges == [(97, 97)]


def test_vowel_signs_stay_with_their_word():
    # GPT-2's \p{L}+ would split "मराठी" around its vowel signs; ours keeps one pre-token.
    assert BPETokenizer()._re.findall("मराठी भाषा") == ["मराठी", " भाषा"]


def test_save_load_and_special_token(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    t2 = BPETokenizer.load(p)
    assert t2.encode(MARATHI) == tok.encode(MARATHI)
    # a tiny corpus can run out of repeated pairs before reaching the requested size
    assert t2.vocab_size == tok.vocab_size <= 400
    assert t2.decode([t2.eot_id]) == EOT


def test_vocab_size_respected(tok):
    assert len(tok.merges) <= 400 - 257
