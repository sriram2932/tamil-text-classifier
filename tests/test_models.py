"""Tests for both models, on a small slice of the real data."""

from pathlib import Path

import pytest

from tamil_text_classifier.data import TOPICS, load_texts, split_texts
from tamil_text_classifier.features import build_vocab
from tamil_text_classifier.metrics import evaluate
from tamil_text_classifier.models import (
    MeanPoolClassifier,
    majority_baseline_accuracy,
    refit_torch_model,
    train_logreg,
    train_torch_model,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "tamil_texts.csv"


@pytest.fixture(scope="module")
def splits():
    texts, topics = load_texts(DATA)
    return split_texts(texts, topics, seed=42)


def test_logreg_trains_and_predicts_known_topics(splits):
    train_texts, train_topics = splits["train"]
    model, report = train_logreg(train_texts, train_topics, seed=42)
    assert report["best_c"] in (0.1, 1.0, 10.0, 100.0)
    assert 0.0 <= report["cv_accuracy"] <= 1.0
    predicted = list(model.predict(["கிரிக்கெட் போட்டியில் இந்திய அணி வெற்றி பெற்றது."]))
    assert predicted[0] in TOPICS


def test_majority_baseline_is_worse_than_random_guess_level(splits):
    train_texts, train_topics = splits["train"]
    test_texts, test_topics = splits["test"]
    accuracy = majority_baseline_accuracy(train_topics, test_topics)
    assert accuracy == pytest.approx(1 / 6, abs=0.05)


def test_torch_model_trains_and_predicts(splits):
    train_texts, train_topics = splits["train"]
    val_texts, val_topics = splits["validation"]
    model, report, best_epoch = train_torch_model(
        train_texts, train_topics, val_texts, val_topics, TOPICS, seed=42, epochs=30, patience=10
    )
    assert report["best_epoch"] == best_epoch
    assert 0.0 <= report["best_val_accuracy"] <= 1.0
    assert isinstance(model, MeanPoolClassifier)


def test_torch_refit_runs_for_the_given_epochs(splits):
    train_texts, train_topics = splits["train"]
    model, info = refit_torch_model(train_texts, train_topics, TOPICS, epochs=3, seed=42)
    assert isinstance(model, MeanPoolClassifier)
    assert set(info["vocab"]) >= {"<pad>", "<unk>"}
    assert info["topics"] == TOPICS


def test_evaluate_reports_per_topic_scores():
    actual = ["sports", "food", "sports", "food"]
    predicted = ["sports", "food", "food", "food"]
    result = evaluate(actual, predicted, TOPICS)
    assert result["accuracy"] == 0.75
    assert result["per_topic"]["sports"]["support"] == 2
    assert result["per_topic"]["sports"]["recall"] == 0.5
    assert len(result["confusion_matrix"]) == len(TOPICS)
