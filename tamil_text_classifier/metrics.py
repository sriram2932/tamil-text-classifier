"""Evaluation: accuracy, macro F1, per-topic scores, confusion matrix."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def evaluate(actual: list[str], predicted: list[str], topics: list[str]) -> dict:
    """Score one set of predictions against the true topics."""
    report = classification_report(
        actual, predicted, labels=topics, target_names=topics, output_dict=True, zero_division=0
    )
    per_topic = {
        topic: {
            "precision": round(float(report[topic]["precision"]), 3),
            "recall": round(float(report[topic]["recall"]), 3),
            "f1": round(float(report[topic]["f1-score"]), 3),
            "support": int(report[topic]["support"]),
        }
        for topic in topics
    }
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 3),
        "macro_f1": round(float(f1_score(actual, predicted, average="macro", zero_division=0)), 3),
        "per_topic": per_topic,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=topics).tolist(),
        "confusion_labels": topics,
    }
