import math
import random
from collections import Counter

import pytest

from minbpe import BasicTokenizer, GPT4Tokenizer, Lattice, RegexTokenizer

TEXT = "the cat sat on the mat, then the other cat sat on that mat 안녕 😉"

def trained(factory):
    tokenizer = factory()
    tokenizer.train(TEXT, 256 + 20)
    return tokenizer

def enumerate_all(vocab, b):
    # brute force reference, every token sequence that spells out b
    if not b:
        return [()]
    return [(idx,) + rest for idx, t in vocab.items() if b.startswith(t)
            for rest in enumerate_all(vocab, b[len(t):])]

def test_count_matches_brute_force():
    tokenizer = trained(BasicTokenizer)
    for text in ["", "t", "the mat", "on that"]:
        assert Lattice(tokenizer).count(text) == len(enumerate_all(tokenizer.vocab, text.encode()))

@pytest.mark.parametrize("alpha", [0.0, 0.7])
def test_sample_follows_the_exact_distribution(alpha):
    tokenizer = trained(BasicTokenizer)
    lattice, rng, n = Lattice(tokenizer), random.Random(0), 20000
    paths = enumerate_all(tokenizer.vocab, b"the mat")
    z = sum(math.exp(-alpha * len(p)) for p in paths)
    seen = Counter(tuple(lattice.sample("the mat", alpha, rng)) for _ in range(n))
    assert set(seen) <= set(paths) and len(paths) > 5
    for p in paths:
        q = math.exp(-alpha * len(p)) / z
        assert abs(seen[p] / n - q) < 5 * math.sqrt(q * (1 - q) / n)

@pytest.mark.parametrize("factory", [BasicTokenizer, RegexTokenizer])
def test_samples_decode_to_the_text(factory):
    tokenizer = trained(factory)
    lattice, rng = Lattice(tokenizer), random.Random(0)
    for alpha in [0, 1, 1000]:
        assert tokenizer.decode(lattice.sample(TEXT, alpha, rng)) == TEXT
    # a large alpha finds a shortest tokenization, which BPE can only match
    assert len(lattice.sample(TEXT, 1000, rng)) <= len(tokenizer.encode(TEXT))

def test_gpt4():
    tokenizer = GPT4Tokenizer()
    lattice = Lattice(tokenizer)
    assert tokenizer.decode(lattice.sample(TEXT, 0.5, random.Random(0))) == TEXT
    assert lattice.count("hello world") > 100

def test_special_tokens_are_not_produced(tmp_path):
    tokenizer = trained(RegexTokenizer)
    tokenizer.register_special_tokens({"the": 999})
    tokenizer.save(str(tmp_path / "t"))
    loaded = RegexTokenizer()
    loaded.load(str(tmp_path / "t.model"))
    assert loaded.vocab[999] == b"the"
    assert 999 not in Lattice(loaded).token_ids.values()
