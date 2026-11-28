"""End to end tests: train from the CLI, then predict from the CLI."""

import csv
import json
from pathlib import Path

from tamil_text_classifier.cli import main
from tamil_text_classifier.data import TOPICS
from tamil_text_classifier.predict import load_model, predict_topics

DATA = Path(__file__).resolve().parents[1] / "data" / "tamil_texts.csv"


def _small_data_file(tmp_path):
    """First 12 sentences per topic, enough for 5-fold CV in training."""
    rows = []
    counts = {topic: 0 for topic in TOPICS}
    with DATA.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if counts[row["topic"]] < 12:
                rows.append(row)
                counts[row["topic"]] += 1
    path = tmp_path / "small.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "topic"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_train_cli_end_to_end(tmp_path, capsys):
    data_path = _small_data_file(tmp_path)
    output_dir = tmp_path / "models"
    assert main(["train", str(data_path), "--output-dir", str(output_dir)]) == 0
    results = json.loads((output_dir / "results.json").read_text(encoding="utf-8"))
    assert results["winner"] in ("logistic_regression", "pytorch_neural_net")
    assert (output_dir / results["model_file"]).exists()
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
    captured = capsys.readouterr()
    assert "Winner on validation macro F1" in captured.out


def test_predict_cli_uses_the_saved_model(tmp_path, capsys):
    data_path = _small_data_file(tmp_path)
    output_dir = tmp_path / "models"
    assert main(["train", str(data_path), "--output-dir", str(output_dir)]) == 0
    sentence = "கிரிக்கெட் போட்டியில் இந்திய அணி வெற்றி பெற்றது."
    assert main(["predict", "--text", sentence, "--model-dir", str(output_dir)]) == 0
    captured = capsys.readouterr()
    assert sentence in captured.out
    assert any(topic in captured.out for topic in TOPICS)


def test_predict_topics_returns_confidence(tmp_path):
    data_path = _small_data_file(tmp_path)
    output_dir = tmp_path / "models"
    assert main(["train", str(data_path), "--output-dir", str(output_dir)]) == 0
    bundle = load_model(output_dir)
    results = predict_topics(bundle, ["இட்லியும் சாம்பாரும் காலை உணவுக்கு நல்லது."])
    assert len(results) == 1
    assert results[0]["topic"] in TOPICS
    assert 0.0 <= results[0]["confidence"] <= 1.0
