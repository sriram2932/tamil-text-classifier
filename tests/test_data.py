"""Tests for loading the data and splitting it."""

from pathlib import Path

import pytest

from tamil_text_classifier.data import DatasetError, TOPICS, describe, load_texts, split_texts

DATA = Path(__file__).resolve().parents[1] / "data" / "tamil_texts.csv"


def test_loads_all_sentences():
    texts, topics = load_texts(DATA)
    assert len(texts) == 150
    assert len(topics) == 150
    assert set(topics) == set(TOPICS)


def test_twenty_five_sentences_per_topic():
    texts, topics = load_texts(DATA)
    summary = describe(texts, topics)
    assert summary["total"] == 150
    assert all(count == 25 for count in summary["topics"].values())


def test_no_sentence_is_empty_or_duplicated():
    texts, _ = load_texts(DATA)
    assert all(text.strip() for text in texts)
    assert len(set(texts)) == len(texts)


def test_split_sizes_and_no_overlap():
    texts, topics = load_texts(DATA)
    splits = split_texts(texts, topics, seed=42)
    assert len(splits["train"][0]) == 90
    assert len(splits["validation"][0]) == 30
    assert len(splits["test"][0]) == 30
    seen = set()
    for split_texts_list, _ in splits.values():
        for text in split_texts_list:
            assert text not in seen
            seen.add(text)
    assert len(seen) == 150


def test_split_is_stratified():
    texts, topics = load_texts(DATA)
    splits = split_texts(texts, topics, seed=42)
    for split_texts_list, split_topics in splits.values():
        for topic in TOPICS:
            assert split_topics.count(topic) == len(split_texts_list) // 6


def test_split_is_reproducible():
    texts, topics = load_texts(DATA)
    first = split_texts(texts, topics, seed=7)
    second = split_texts(texts, topics, seed=7)
    assert first == second


def test_unknown_topic_is_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("text,topic\nஒரு வாக்கியம்,unknown\n", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_texts(bad)


def test_missing_file_is_rejected():
    with pytest.raises(DatasetError):
        load_texts("no-such-file.csv")
