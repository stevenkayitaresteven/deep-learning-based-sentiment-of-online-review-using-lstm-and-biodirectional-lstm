"""Ranking logic: put negative (bad) reviews on top.

Kept free of PyTorch so the ordering rule is easy to read and to test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

NEGATIVE = "negative"
POSITIVE = "positive"


@dataclass
class RankedReview:
    """One review with its predicted sentiment and its place in the ranking."""

    text: str
    label: str  # "negative" or "positive"
    p_negative: float  # model probability that the review is negative
    p_positive: float
    confidence: float  # probability of the predicted label
    rank: int = 0  # 1 = shown first
    meta: dict[str, Any] | None = None  # caller data carried through (id, author, ...)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def label_from_probability(p_negative: float, threshold: float = 0.5) -> str:
    return NEGATIVE if p_negative >= threshold else POSITIVE


def rank_reviews(
    texts: Iterable[str],
    p_negative: Iterable[float],
    threshold: float = 0.5,
    metas: Iterable[dict[str, Any] | None] | None = None,
) -> list[RankedReview]:
    """Label each review and sort so bad reviews come first.

    Ordering rule:
      1. every review predicted negative comes before every review predicted positive;
      2. inside each group, reviews are sorted by P(negative), highest first, so the
         most clearly negative review is at the very top and the most clearly
         positive review is at the very bottom.
    Ties keep their original order (Python's sort is stable).
    """
    texts = list(texts)
    probs = [float(p) for p in p_negative]
    if len(texts) != len(probs):
        raise ValueError("texts and p_negative must have the same length")
    meta_list = list(metas) if metas is not None else [None] * len(texts)
    if len(meta_list) != len(texts):
        raise ValueError("metas must have the same length as texts")

    reviews = []
    for text, p_neg, meta in zip(texts, probs, meta_list):
        label = label_from_probability(p_neg, threshold)
        reviews.append(
            RankedReview(
                text=text,
                label=label,
                p_negative=p_neg,
                p_positive=1.0 - p_neg,
                confidence=p_neg if label == NEGATIVE else 1.0 - p_neg,
                meta=meta,
            )
        )

    reviews.sort(key=lambda r: (r.label != NEGATIVE, -r.p_negative))
    for position, review in enumerate(reviews, start=1):
        review.rank = position
    return reviews


def summarize(reviews: list[RankedReview]) -> dict[str, Any]:
    total = len(reviews)
    negatives = sum(r.label == NEGATIVE for r in reviews)
    return {
        "total": total,
        "negative": negatives,
        "positive": total - negatives,
        "negative_share": (negatives / total) if total else 0.0,
    }
