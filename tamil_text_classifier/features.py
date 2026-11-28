"""Features for the two models.

The baseline uses TF-IDF over word unigrams and bigrams. Tamil words
are separated by spaces, so plain whitespace splitting works for both
models. The neural net gets the same tokens as integer ids, looked up
in a vocabulary built from the training sentences only.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def build_tfidf() -> TfidfVectorizer:
    """Word TF-IDF, unigrams and bigrams.

    The default token pattern keeps Unicode word characters, which
    covers Tamil letters. Single character words are dropped, since a
    one-letter token on its own carries almost no topic signal.
    """
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)


def tokenise(text: str) -> list[str]:
    """Split a Tamil sentence on whitespace."""
    return text.split()


def build_vocab(texts: list[str], max_size: int = 5000) -> dict[str, int]:
    """Word to id map from training sentences, most frequent first.

    Index 0 is padding and index 1 is the unknown word token, so words
    the model never saw in training map to 1 instead of crashing.
    """
    counts: dict[str, int] = {}
    for text in texts:
        for token in tokenise(text):
            counts[token] = counts.get(token, 0) + 1
    ordered = sorted(counts, key=lambda word: (-counts[word], word))[: max_size - 2]
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for index, word in enumerate(ordered, start=2):
        vocab[word] = index
    return vocab


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    """Turn a sentence into token ids, unknown words become 1."""
    return [vocab.get(token, vocab[UNK_TOKEN]) for token in tokenise(text)]
