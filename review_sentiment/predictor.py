"""Load a trained checkpoint and score / rank new reviews."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .config import MODELS_DIR
from .data import Vocab, pad_batch, tokenize
from .model import load_checkpoint
from .ranking import RankedReview, rank_reviews


class ReviewSentimentPredictor:
    """Wraps a trained LSTM/BiLSTM checkpoint for inference.

    >>> predictor = ReviewSentimentPredictor.from_checkpoint("models/bilstm.pt")
    >>> ranked = predictor.rank(["Great food!", "Cold food and rude staff."])
    >>> ranked[0].label
    'negative'
    """

    def __init__(self, model, vocab: Vocab, max_len: int, model_type: str, metadata: dict | None = None):
        self.model = model.eval()
        self.vocab = vocab
        self.max_len = max_len
        self.model_type = model_type
        self.metadata = metadata or {}

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "ReviewSentimentPredictor":
        model, payload = load_checkpoint(Path(path))
        return cls(model, Vocab(payload["vocab"]), payload["max_len"], payload["model_type"], payload.get("extra"))

    @classmethod
    def from_name(cls, model_type: str, models_dir: str | Path = MODELS_DIR) -> "ReviewSentimentPredictor":
        return cls.from_checkpoint(Path(models_dir) / f"{model_type}.pt")

    @torch.no_grad()
    def predict_negative_proba(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        """P(negative) for each review, in input order."""
        if len(texts) == 0:
            return np.zeros(0)
        encoded = [self.vocab.encode(tokenize(t), self.max_len) for t in texts]
        # Score reviews of similar length together to minimise padding.
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        p_negative = np.empty(len(encoded), dtype=np.float64)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            tokens, lengths = pad_batch([encoded[i] for i in idx])
            p_positive = torch.sigmoid(self.model(tokens, lengths)).numpy()
            p_negative[idx] = 1.0 - p_positive
        return p_negative

    def predict(self, texts: Sequence[str], threshold: float = 0.5) -> list[RankedReview]:
        """Label reviews, keeping the input order (``rank`` is left at 0)."""
        p_negative = self.predict_negative_proba(texts)
        ranked = rank_reviews(texts, p_negative, threshold, metas=[{"index": i} for i in range(len(texts))])
        ranked.sort(key=lambda r: r.meta["index"])
        for r in ranked:
            r.rank = 0
            r.meta = None
        return ranked

    def rank(
        self,
        texts: Sequence[str],
        threshold: float = 0.5,
        metas: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[RankedReview]:
        """Label reviews and sort them so the negative ones are on top."""
        return rank_reviews(texts, self.predict_negative_proba(texts), threshold, metas)
