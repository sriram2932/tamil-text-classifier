"""Load the labelled Tamil sentences and split them for training.

The split is stratified by topic, and it happens before any model is
built, so no model ever sees the test sentences while it is being
trained or picked.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

TOPICS = ["construction", "education", "food", "health", "sports", "technology"]

TOPIC_LABELS = {
    "construction": "Construction",
    "education": "Education",
    "food": "Food",
    "health": "Health",
    "sports": "Sports",
    "technology": "Technology",
}


class DatasetError(ValueError):
    """Raised when the data file is missing, empty or badly formed."""


def load_texts(path: str | Path) -> tuple[list[str], list[str]]:
    """Read a CSV with `text` and `topic` columns.

    Returns the sentences and their topic labels in file order.
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Data file not found: {path}")
    texts: list[str] = []
    topics: list[str] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "text" not in reader.fieldnames or "topic" not in reader.fieldnames:
            raise DatasetError("Data file must have `text` and `topic` columns")
        for row in reader:
            text = (row["text"] or "").strip()
            topic = (row["topic"] or "").strip()
            if not text:
                raise DatasetError("Found an empty sentence in the data file")
            if topic not in TOPICS:
                raise DatasetError(f"Unknown topic {topic!r}; expected one of {TOPICS}")
            texts.append(text)
            topics.append(topic)
    if not texts:
        raise DatasetError("Data file has no rows")
    return texts, topics


def describe(texts: list[str], topics: list[str]) -> dict:
    """Small summary of a loaded dataset: size and per-topic counts."""
    counts = Counter(topics)
    return {
        "total": len(texts),
        "topics": {topic: counts.get(topic, 0) for topic in TOPICS},
    }


def split_texts(
    texts: list[str],
    topics: list[str],
    seed: int = 42,
    train_size: float = 0.6,
    val_size: float = 0.2,
) -> dict[str, tuple[list[str], list[str]]]:
    """Stratified train, validation and test split.

    Every topic appears in each split in the same proportion as the
    full data. The test split is carved out first, then validation is
    carved out of what is left, so the three sets never overlap.
    """
    if not 0 < train_size < 1 or not 0 < val_size < 1 or train_size + val_size >= 1:
        raise DatasetError("train_size and val_size must be between 0 and 1 and leave room for a test set")
    test_size = 1.0 - train_size - val_size
    rest_texts, test_texts, rest_topics, test_topics = train_test_split(
        texts, topics, test_size=test_size, random_state=seed, stratify=topics
    )
    val_fraction_of_rest = val_size / (train_size + val_size)
    train_texts, val_texts, train_topics, val_topics = train_test_split(
        rest_texts, rest_topics, test_size=val_fraction_of_rest, random_state=seed, stratify=rest_topics
    )
    return {
        "train": (train_texts, train_topics),
        "validation": (val_texts, val_topics),
        "test": (test_texts, test_topics),
    }
