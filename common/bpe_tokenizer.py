"""
A from-scratch Byte Pair Encoding (BPE) tokenizer in the style of GPT-1.

GPT-1 (following Sennrich et al., 2016) works on *characters* inside *words*:

  1. Split text into words and punctuation.
  2. Write every word as characters, marking the last one with "</w>" (end of word),
     e.g. "low" -> ("l", "o", "w</w>").
  3. Repeatedly find the most frequent adjacent pair of symbols in the corpus and merge it
     into a new symbol ("l" + "o" -> "lo"). Each merge adds one token to the vocabulary.
  4. To encode new text, replay the learned merges in the order they were learned.

The "</w>" marker lets the decoder know where to put spaces back. Spacing around
punctuation is restored with a few heuristics, so the round trip is only exact for
normally spaced text. GPT-2 fixed this with byte-level BPE.
"""
import json
import re
from collections import Counter, defaultdict

END_OF_WORD = "</w>"

# A "word" is a run of letters/digits (keeping contractions like "I'll" together),
# a single punctuation character, or a newline (kept, since it shapes the text).
PRETOKENIZE_PATTERN = re.compile(r"\n|[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")


class BPETokenizer:
    def __init__(self):
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.newline_token = "\n"
        self.special_tokens = [self.pad_token, self.unk_token, self.newline_token]

        self.merges = []            # list of (left, right) pairs, in the order they were learned
        self.token2id = {}
        self.id2token = {}
        self._merge_ranks = {}      # pair -> position in self.merges (lower = learned earlier)
        self._cache = {}            # word -> list of token strings

    # ------------------------------------------------------------------ helpers
    @property
    def vocab_size(self):
        return len(self.token2id)

    @property
    def pad_id(self):
        return self.token2id[self.pad_token]

    @staticmethod
    def pretokenize(text):
        return PRETOKENIZE_PATTERN.findall(text)

    @staticmethod
    def word_to_symbols(word):
        """'low' -> ('l', 'o', 'w</w>')"""
        return tuple(word[:-1]) + (word[-1] + END_OF_WORD,)

    def _add_token(self, token):
        if token not in self.token2id:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx] = token

    # ------------------------------------------------------------------ training
    def train(self, text, vocab_size, verbose=True):
        """Learn merges from `text` until the vocabulary has `vocab_size` tokens."""
        # Count how often every word occurs; we merge on unique words weighted by frequency,
        # which is much faster than walking over the raw text.
        word_freqs = Counter(w for w in self.pretokenize(text) if w != "\n")
        words = [list(self.word_to_symbols(w)) for w in word_freqs]
        freqs = list(word_freqs.values())

        # Base vocabulary: special tokens + every symbol that appears in the corpus
        for token in self.special_tokens:
            self._add_token(token)
        for symbol in sorted({s for word in words for s in word}):
            self._add_token(symbol)

        # pair_counts[(a, b)]  = how often a is directly followed by b (frequency weighted)
        # pair_to_words[(a, b)] = which words contain that pair, so a merge only touches those
        pair_counts = Counter()
        pair_to_words = defaultdict(set)
        for i, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[i]
                pair_to_words[pair].add(i)

        num_merges = vocab_size - self.vocab_size
        for step in range(num_merges):
            if not pair_counts:
                break  # every word is already a single token
            best = max(pair_counts, key=pair_counts.get)
            if pair_counts[best] < 2:
                break  # merging a pair seen once would just memorise a rare word
            merged = best[0] + best[1]
            self.merges.append(best)
            self._add_token(merged)

            # Re-write only the words that contain the best pair
            for i in list(pair_to_words[best]):
                word, freq = words[i], freqs[i]
                # Remove this word's old pair counts ...
                for pair in zip(word, word[1:]):
                    pair_counts[pair] -= freq
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    pair_to_words[pair].discard(i)
                # ... merge every occurrence of the pair ...
                new_word, j = [], 0
                while j < len(word):
                    if j < len(word) - 1 and (word[j], word[j + 1]) == best:
                        new_word.append(merged)
                        j += 2
                    else:
                        new_word.append(word[j])
                        j += 1
                words[i] = new_word
                # ... and add the new pair counts back
                for pair in zip(new_word, new_word[1:]):
                    pair_counts[pair] += freq
                    pair_to_words[pair].add(i)

            if verbose and (step + 1) % 500 == 0:
                print(f"  BPE merge {step + 1}/{num_merges}: {best} -> {merged!r}")

        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._cache = {}
        return self

    # ------------------------------------------------------------------ encoding
    def _bpe(self, word):
        """Apply the learned merges to one word, lowest rank (earliest learned) first."""
        if word in self._cache:
            return self._cache[word]
        symbols = list(self.word_to_symbols(word))
        while len(symbols) > 1:
            pairs = list(zip(symbols, symbols[1:]))
            best = min(pairs, key=lambda p: self._merge_ranks.get(p, float("inf")))
            if best not in self._merge_ranks:
                break  # no more learned merges apply
            new_symbols, j = [], 0
            while j < len(symbols):
                if j < len(symbols) - 1 and (symbols[j], symbols[j + 1]) == best:
                    new_symbols.append(symbols[j] + symbols[j + 1])
                    j += 2
                else:
                    new_symbols.append(symbols[j])
                    j += 1
            symbols = new_symbols
        self._cache[word] = symbols
        return symbols

    def encode(self, text):
        ids = []
        unk = self.token2id[self.unk_token]
        for word in self.pretokenize(text):
            if word == "\n":
                ids.append(self.token2id[self.newline_token])
                continue
            ids.extend(self.token2id.get(tok, unk) for tok in self._bpe(word))
        return ids

    def decode(self, ids):
        tokens = [self.id2token[int(i)] for i in ids]
        tokens = [t for t in tokens if t != self.pad_token]
        text = "".join(tokens).replace(END_OF_WORD, " ")
        # Undo the spaces the word split introduced around punctuation and newlines
        text = re.sub(r" ([,.;:!?])", r"\1", text)
        text = re.sub(r" *\n *", "\n", text)
        return text.rstrip(" ")

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "vocab": self.token2id}, f)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok.merges = [tuple(p) for p in data["merges"]]
        tok.token2id = data["vocab"]
        tok.id2token = {i: t for t, i in tok.token2id.items()}
        tok._merge_ranks = {pair: rank for rank, pair in enumerate(tok.merges)}
        return tok
