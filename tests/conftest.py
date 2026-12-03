"""Shared fixtures: a tiny BiLSTM trained in seconds on synthetic reviews.

The tests never need the Yelp dataset or the full trained checkpoints.
"""

from __future__ import annotations

import os
import random

import pytest
import torch
from torch import nn

os.environ.setdefault("REVIEW_APP_NO_AUTOLOAD", "1")

from review_sentiment.data import Vocab, pad_batch, tokenize  # noqa: E402
from review_sentiment.model import build_model, save_checkpoint  # noqa: E402

POSITIVE_WORDS = ["great", "love", "excellent", "friendly", "delicious", "amazing", "wonderful"]
NEGATIVE_WORDS = ["terrible", "awful", "rude", "cold", "dirty", "worst", "disgusting"]
FILLER = ["the", "food", "staff", "was", "and", "service", "place", "very", "really", "here"]


def synthetic_reviews(n: int, seed: int = 0) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    texts, labels = [], []
    for i in range(n):
        label = i % 2
        words = rng.sample(FILLER, 4) + rng.sample(POSITIVE_WORDS if label else NEGATIVE_WORDS, 2)
        rng.shuffle(words)
        texts.append(" ".join(words))
        labels.append(label)
    return texts, labels


def train_tiny_model(model_type: str = "bilstm", steps: int = 150):
    torch.manual_seed(0)
    texts, labels = synthetic_reviews(400)
    tokens = [tokenize(t) for t in texts]
    vocab = Vocab.build(tokens, max_size=100, min_freq=1)
    model = build_model(model_type, len(vocab), embed_dim=16, hidden_dim=16, num_layers=1, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.BCEWithLogitsLoss()
    encoded = [vocab.encode(t) for t in tokens]
    y_all = torch.tensor(labels, dtype=torch.float32)
    for step in range(steps):
        idx = [(step * 32 + j) % len(encoded) for j in range(32)]
        x, lengths = pad_batch([encoded[i] for i in idx])
        loss = loss_fn(model(x, lengths), y_all[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model, vocab


@pytest.fixture(scope="session")
def tiny_models_dir(tmp_path_factory):
    """A models/ folder holding a tiny trained bilstm.pt (no lstm.pt on purpose)."""
    d = tmp_path_factory.mktemp("models")
    model, vocab = train_tiny_model("bilstm")
    save_checkpoint(d / "bilstm.pt", model, vocab.itos, "bilstm", max_len=32)
    return d
