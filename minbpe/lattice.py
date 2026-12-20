"""
BPE maps a string to one sequence of tokens, but the vocabulary usually allows a
great many others that decode to exactly the same text. This file works with all of
them at once, as paths through a lattice whose nodes are byte offsets:

    h e l l o      a path from the left end to the right end is one tokenization
    0 1 2 3 4 5    e.g. [hell][o] is the path 0 -> 4 -> 5

Dynamic programming over the offsets lets us count every path, and draw one at random
from the exact distribution, without ever listing them.

Why sample? Training a language model on random re-tokenizations of its text makes it
robust to how words get split ("subword regularization", https://arxiv.org/abs/1804.10959).
Usually that needs a tokenizer trained for it, here any trained BPE vocabulary will do.
"""
import math
import random

import regex as re

class Lattice:

    def __init__(self, tokenizer):
        self.pattern = tokenizer.pattern
        # GPT4Tokenizer permutes the raw bytes before looking them up, see gpt4.py
        self.byte_shuffle = getattr(tokenizer, "byte_shuffle", None)
        # special tokens are never produced from ordinary text. load() puts them in vocab
        special = set(tokenizer.special_tokens.values())
        self.token_ids = {t: idx for idx, t in tokenizer.vocab.items() if idx not in special}
        self.max_len = max(len(t) for t in self.token_ids)

    def _chunks(self, text):
        # tokens never cross the boundaries of the split pattern, if there is one
        for chunk in re.findall(self.pattern, text) if self.pattern else [text]:
            b = chunk.encode("utf-8")
            yield bytes(self.byte_shuffle[x] for x in b) if self.byte_shuffle else b

    def _edges(self, b, i):
        # all the tokens that could come next at offset i, as (end offset, token id)
        for j in range(i + 1, min(i + self.max_len, len(b)) + 1):
            idx = self.token_ids.get(b[i:j])
            if idx is not None:
                yield j, idx

    def count(self, text):
        """The exact number of token sequences that decode to text."""
        total = 1
        for b in self._chunks(text):
            ways = [0] * len(b) + [1] # ways[i] = number of paths from i to the end
            for i in reversed(range(len(b))):
                ways[i] = sum(ways[j] for j, _ in self._edges(b, i))
            total *= ways[0]
        return total

    def sample(self, text, alpha=1.0, rng=random):
        """
        Draw token ids that decode to text, with probability proportional to
        exp(-alpha * number of tokens). alpha=0 is uniform over all tokenizations, and
        a large alpha approaches the shortest ones. Special tokens are not handled.
        """
        ids = []
        for b in self._chunks(text):
            # log_z[i] = log of the total weight of all paths from i to the end
            log_z = [0.0] * (len(b) + 1)
            for i in reversed(range(len(b))):
                terms = [log_z[j] - alpha for j, _ in self._edges(b, i)]
                top = max(terms)
                log_z[i] = top + math.log(sum(math.exp(t - top) for t in terms))
            # walk left to right, taking each edge in proportion to the weight behind it
            i = 0
            while i < len(b):
                edges = list(self._edges(b, i))
                weights = [math.exp(log_z[j] - alpha - log_z[i]) for j, _ in edges]
                i, idx = rng.choices(edges, weights)[0]
                ids.append(idx)
        return ids
