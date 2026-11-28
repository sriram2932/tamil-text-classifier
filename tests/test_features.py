"""Tests for TF-IDF features and the neural net vocabulary."""

from tamil_text_classifier.features import build_tfidf, build_vocab, encode, tokenise


def test_tokenise_splits_on_whitespace():
    assert tokenise("கணினியில் புதிய மென்பொருள் நிறுவப்பட்டது.") == [
        "கணினியில்",
        "புதிய",
        "மென்பொருள்",
        "நிறுவப்பட்டது.",
    ]


def test_tfidf_fits_tamil_text():
    texts = ["கிரிக்கெட் போட்டியில் இந்திய அணி வெற்றி பெற்றது.", "கணினியில் புதிய மென்பொருள் நிறுவப்பட்டது."]
    matrix = build_tfidf().fit_transform(texts)
    assert matrix.shape[0] == 2
    assert matrix.shape[1] > 0


def test_tfidf_ignores_unseen_words_gracefully():
    vectoriser = build_tfidf().fit(["கிரிக்கெட் போட்டியில் அணி வெற்றி பெற்றது."])
    matrix = vectoriser.transform(["முற்றிலும் புதிய சொற்கள் இங்கே"])
    assert matrix.shape[0] == 1


def test_vocab_has_pad_and_unknown_tokens():
    vocab = build_vocab(["கணினி மென்பொருள்", "கணினி வன்பொருள்"])
    assert vocab["<pad>"] == 0
    assert vocab["<unk>"] == 1
    assert vocab["கணினி"] == 2


def test_encode_maps_unknown_words_to_one():
    vocab = build_vocab(["கணினி மென்பொருள்"])
    assert encode("கணினி புதியது", vocab) == [vocab["கணினி"], 1]
