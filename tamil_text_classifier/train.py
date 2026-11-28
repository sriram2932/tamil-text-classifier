"""Train both models, compare them on validation, refit the winner
on train plus validation, and score it once on the held-out test set.

The test set is scored exactly once, at the end. Nothing in model
selection or training ever looks at it.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import torch

from .data import TOPICS, load_texts, split_texts
from .features import build_vocab, encode
from .metrics import evaluate
from .models import (
    MeanPoolClassifier,
    majority_baseline_accuracy,
    refit_torch_model,
    train_logreg,
    train_torch_model,
)


def _torch_predict(model: MeanPoolClassifier, vocab: dict, texts: list[str], topics: list[str]) -> list[str]:
    model.eval()
    encoded = [encode(text, vocab) for text in texts]
    width = max(len(row) for row in encoded)
    padded = torch.zeros((len(encoded), width), dtype=torch.long)
    for row_index, row in enumerate(encoded):
        padded[row_index, : len(row)] = torch.tensor(row)
    with torch.no_grad():
        predictions = model(padded).argmax(dim=1).tolist()
    return [topics[index] for index in predictions]


def run_training(data_path: str | Path, output_dir: str | Path, seed: int = 42) -> dict:
    """Full training run. Returns the results dict, also saved as JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    texts, topics = load_texts(data_path)
    splits = split_texts(texts, topics, seed=seed)
    train_texts, train_topics = splits["train"]
    val_texts, val_topics = splits["validation"]
    test_texts, test_topics = splits["test"]

    results: dict = {
        "seed": seed,
        "split_sizes": {name: len(pair[0]) for name, pair in splits.items()},
        "majority_baseline_test_accuracy": majority_baseline_accuracy(train_topics, test_topics),
    }

    logreg, logreg_report = train_logreg(train_texts, train_topics, seed=seed)
    logreg_val_pred = list(logreg.predict(val_texts))
    logreg_val = evaluate(val_topics, logreg_val_pred, TOPICS)
    results["logistic_regression"] = {**logreg_report, "validation": logreg_val}

    torch_model, torch_report, best_epoch = train_torch_model(
        train_texts, train_topics, val_texts, val_topics, TOPICS, seed=seed
    )
    torch_vocab = build_vocab(train_texts)
    torch_val_pred = _torch_predict(torch_model, torch_vocab, val_texts, TOPICS)
    torch_val = evaluate(val_topics, torch_val_pred, TOPICS)
    results["pytorch_neural_net"] = {**torch_report, "validation": torch_val}

    if logreg_val["macro_f1"] >= torch_val["macro_f1"]:
        winner = "logistic_regression"
    else:
        winner = "pytorch_neural_net"
    results["winner"] = winner

    combined_texts = train_texts + val_texts
    combined_topics = train_topics + val_topics
    if winner == "logistic_regression":
        final_model, _ = train_logreg(combined_texts, combined_topics, seed=seed)
        joblib.dump(final_model, output_dir / "logreg_model.joblib")
        stale = output_dir / "torch_model.pt"
        if stale.exists():
            stale.unlink()
        results["model_file"] = "logreg_model.joblib"
        test_pred = list(final_model.predict(test_texts))
    else:
        final_model, save_info = refit_torch_model(
            combined_texts, combined_topics, TOPICS, epochs=max(best_epoch, 1), seed=seed
        )
        torch.save(
            {
                "state_dict": final_model.state_dict(),
                "vocab": save_info["vocab"],
                "topics": save_info["topics"],
                "embed_dim": 64,
                "hidden_dim": 64,
            },
            output_dir / "torch_model.pt",
        )
        stale = output_dir / "logreg_model.joblib"
        if stale.exists():
            stale.unlink()
        results["model_file"] = "torch_model.pt"
        test_pred = _torch_predict(final_model, save_info["vocab"], test_texts, TOPICS)

    results["test"] = evaluate(test_topics, test_pred, TOPICS)
    results["test_predictions"] = [
        {"text": text, "actual": actual, "predicted": predicted}
        for text, actual, predicted in zip(test_texts, test_topics, test_pred)
    ]
    (output_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def print_results(results: dict) -> None:
    """Plain text summary of a training run."""
    print(f"Split sizes: {results['split_sizes']}")
    print(f"Majority-class baseline test accuracy: {results['majority_baseline_test_accuracy']:.3f}")
    for name in ("logistic_regression", "pytorch_neural_net"):
        entry = results[name]
        val = entry["validation"]
        extra = ""
        if name == "logistic_regression":
            extra = f" (C={entry['best_c']}, 5-fold CV accuracy {entry['cv_accuracy']:.3f})"
        else:
            extra = f" (best epoch {entry['best_epoch']} of {entry['epochs_run']})"
        print(f"{name}{extra}: validation accuracy {val['accuracy']:.3f}, macro F1 {val['macro_f1']:.3f}")
    print(f"Winner on validation macro F1: {results['winner']}")
    test = results["test"]
    print(f"Test accuracy: {test['accuracy']:.3f}, macro F1: {test['macro_f1']:.3f}")
    for topic, scores in test["per_topic"].items():
        print(f"  {topic}: precision {scores['precision']:.3f}, recall {scores['recall']:.3f}, F1 {scores['f1']:.3f}")
