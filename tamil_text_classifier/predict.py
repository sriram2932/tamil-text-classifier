"""Predict the topic of a Tamil sentence with the saved winning model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import torch

from .features import encode
from .models import MeanPoolClassifier


class ModelNotFoundError(FileNotFoundError):
    """Raised when no trained model is saved in the model directory."""


def load_model(model_dir: str | Path):
    """Load the saved winner and its metadata from a training run."""
    model_dir = Path(model_dir)
    results_path = model_dir / "results.json"
    if not results_path.exists():
        raise ModelNotFoundError(f"No results.json in {model_dir}; train a model first")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    model_file = model_dir / results["model_file"]
    if not model_file.exists():
        raise ModelNotFoundError(f"Saved model not found: {model_file}")
    if results["winner"] == "logistic_regression":
        return joblib.load(model_file), results
    saved = torch.load(model_file, map_location="cpu", weights_only=False)
    model = MeanPoolClassifier(
        len(saved["vocab"]), len(saved["topics"]), saved["embed_dim"], saved["hidden_dim"]
    )
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return (model, saved["vocab"], saved["topics"]), results


def predict_topics(model_bundle, texts: list[str]) -> list[dict]:
    """Predict a topic and a confidence for each sentence.

    Confidence is the winning class probability. For the neural net
    it comes from the softmax; for logistic regression it comes from
    the model's own predicted probabilities.
    """
    model, results = model_bundle
    if results["winner"] == "logistic_regression":
        probabilities = model.predict_proba(texts)
        classes = list(model.classes_)
        output = []
        for row in probabilities:
            index = int(row.argmax())
            output.append({"topic": classes[index], "confidence": round(float(row[index]), 3)})
        return output
    torch_model, vocab, topics = model
    encoded = [encode(text, vocab) for text in texts]
    width = max(len(row) for row in encoded)
    padded = torch.zeros((len(encoded), width), dtype=torch.long)
    for row_index, row in enumerate(encoded):
        padded[row_index, : len(row)] = torch.tensor(row)
    with torch.no_grad():
        logits = torch_model(padded)
        probabilities = torch.softmax(logits, dim=1)
    output = []
    for row in probabilities:
        index = int(row.argmax())
        output.append({"topic": topics[index], "confidence": round(float(row[index]), 3)})
    return output
