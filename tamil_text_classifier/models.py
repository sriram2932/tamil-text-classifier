"""The two models and how each one is trained.

Baseline: logistic regression on TF-IDF features. Its C value is
picked by 5-fold cross-validation on the training set, not by looking
at the validation set.

Neural net: a small PyTorch classifier. Each sentence becomes the mean
of its word embeddings, then one hidden layer and a linear head.
Trained with Adam and early stopping on the validation set. On 90
training sentences it is expected to lose to the baseline, and the
training report says so plainly instead of hiding it.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from .features import build_tfidf, build_vocab, encode

LOGREG_C_GRID = [0.1, 1.0, 10.0, 100.0]


def majority_baseline_accuracy(train_topics: list[str], test_topics: list[str]) -> float:
    """Accuracy of always guessing the most common training topic.

    This is the floor. Any model that cannot beat it has learned
    nothing at all.
    """
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[0]] * len(train_topics), train_topics)
    return float(model.score([[0]] * len(test_topics), test_topics))


def train_logreg(
    train_texts: list[str],
    train_topics: list[str],
    seed: int = 42,
) -> tuple[Pipeline, dict]:
    """Logistic regression on TF-IDF, with C picked by 5-fold CV."""
    best_c: float | None = None
    best_cv: float = -1.0
    cv_scores: dict[float, float] = {}
    for c_value in LOGREG_C_GRID:
        pipeline = Pipeline(
            [
                ("tfidf", build_tfidf()),
                ("clf", LogisticRegression(C=c_value, max_iter=2000, random_state=seed)),
            ]
        )
        scores = cross_val_score(pipeline, train_texts, train_topics, cv=5, scoring="accuracy")
        cv_scores[c_value] = float(scores.mean())
        if cv_scores[c_value] > best_cv:
            best_cv = cv_scores[c_value]
            best_c = c_value
    pipeline = Pipeline(
        [
            ("tfidf", build_tfidf()),
            ("clf", LogisticRegression(C=best_c, max_iter=2000, random_state=seed)),
        ]
    )
    pipeline.fit(train_texts, train_topics)
    return pipeline, {"best_c": best_c, "cv_accuracy": best_cv, "cv_by_c": cv_scores}


class MeanPoolClassifier(nn.Module):
    """Mean of word embeddings, one hidden layer, linear head."""

    def __init__(self, vocab_size: int, num_topics: int, embed_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(0.3)
        self.hidden = nn.Linear(embed_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_topics)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)
        mask = (token_ids != 0).unsqueeze(-1).float()
        summed = (embedded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / lengths
        return self.head(self.dropout(torch.relu(self.hidden(pooled))))


def train_torch_model(
    train_texts: list[str],
    train_topics: list[str],
    val_texts: list[str],
    val_topics: list[str],
    topics: list[str],
    seed: int = 42,
    epochs: int = 120,
    patience: int = 15,
    batch_size: int = 16,
    embed_dim: int = 64,
    hidden_dim: int = 64,
    learning_rate: float = 0.005,
) -> tuple[MeanPoolClassifier, dict, int]:
    """Train the neural net with early stopping on validation accuracy.

    Returns the model, a small report, and the number of epochs the
    best model was trained for, so a final refit can use the same
    count without peeking at the test set.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    topic_to_index = {topic: index for index, topic in enumerate(topics)}
    vocab = build_vocab(train_texts)

    def to_tensor(texts: list[str], labels: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [encode(text, vocab) for text in texts]
        width = max(len(row) for row in encoded)
        padded = np.zeros((len(encoded), width), dtype=np.int64)
        for row_index, row in enumerate(encoded):
            padded[row_index, : len(row)] = row
        targets = torch.tensor([topic_to_index[label] for label in labels], dtype=torch.long)
        return torch.tensor(padded, dtype=torch.long), targets

    train_x, train_y = to_tensor(train_texts, train_topics)
    val_x, val_y = to_tensor(val_texts, val_topics)

    model = MeanPoolClassifier(len(vocab), len(topics), embed_dim, hidden_dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    best_val_accuracy = -1.0
    best_state: dict | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x))
        total_loss = 0.0
        for start in range(0, len(train_x), batch_size):
            batch = order[start : start + batch_size]
            optimiser.zero_grad()
            outputs = model(train_x[batch])
            loss = loss_fn(outputs, train_y[batch])
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val_pred = model(val_x).argmax(dim=1)
            val_accuracy = float((val_pred == val_y).float().mean())
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_x), "val_accuracy": val_accuracy})
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    report = {
        "vocab_size": len(vocab),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_accuracy": best_val_accuracy,
        "history": history,
    }
    return model, report, best_epoch


def refit_torch_model(
    train_texts: list[str],
    train_topics: list[str],
    topics: list[str],
    epochs: int,
    seed: int = 42,
    embed_dim: int = 64,
    hidden_dim: int = 64,
    learning_rate: float = 0.005,
    batch_size: int = 16,
) -> tuple[MeanPoolClassifier, dict]:
    """Refit the neural net on train plus validation for `epochs` epochs.

    No early stopping here, because the validation set is now part of
    training. The epoch count comes from the earlier run, so the test
    set is never used to decide when to stop.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    topic_to_index = {topic: index for index, topic in enumerate(topics)}
    vocab = build_vocab(train_texts)
    encoded = [encode(text, vocab) for text in train_texts]
    width = max(len(row) for row in encoded)
    padded = np.zeros((len(encoded), width), dtype=np.int64)
    for row_index, row in enumerate(encoded):
        padded[row_index, : len(row)] = row
    train_x = torch.tensor(padded, dtype=torch.long)
    train_y = torch.tensor([topic_to_index[label] for label in train_topics], dtype=torch.long)

    model = MeanPoolClassifier(len(vocab), len(topics), embed_dim, hidden_dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_x))
        for start in range(0, len(train_x), batch_size):
            batch = order[start : start + batch_size]
            optimiser.zero_grad()
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimiser.step()
    return model, {"vocab": vocab, "topics": topics}
