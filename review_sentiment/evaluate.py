"""Evaluate trained checkpoints on held-out reviews.

Usage:
    python -m review_sentiment.evaluate --model bilstm
    python -m review_sentiment.evaluate --model lstm --checkpoint models/lstm.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from .config import MODELS_DIR, REPORTS_DIR, YELP_DIR
from .data import BucketBatchSampler, ReviewDataset, Vocab, collate_reviews, read_yelp_csv
from .model import SentimentRNN, load_checkpoint


@torch.no_grad()
def predict_dataset(
    model: SentimentRNN, dataset: ReviewDataset, batch_size: int = 256, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, P(positive)) for every review, in dataset order."""
    model.eval()
    sampler = BucketBatchSampler(dataset.lengths, batch_size, shuffle=False)
    order = [i for batch in sampler for i in batch]
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_reviews)
    probs = []
    for tokens, lengths, _ in loader:
        probs.append(torch.sigmoid(model(tokens.to(device), lengths)).cpu())
    p_pos = np.empty(len(dataset), dtype=np.float64)
    p_pos[order] = torch.cat(probs).numpy()
    return np.asarray(dataset.labels), p_pos


def compute_metrics(y_true: np.ndarray, p_positive: np.ndarray, threshold: float = 0.5) -> dict:
    """Classification metrics, with extra focus on catching negative reviews."""
    y_pred = (p_positive >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    p_negative = 1.0 - p_positive
    return {
        "n_reviews": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, p_positive)),
        # How well sorting by P(negative) puts real bad reviews at the top of the list.
        "negative_ranking_average_precision": float(average_precision_score(1 - y_true, p_negative)),
        "negative": {
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": float(f1[0]),
            "support": int(support[0]),
        },
        "positive": {
            "precision": float(precision[1]),
            "recall": float(recall[1]),
            "f1": float(f1[1]),
            "support": int(support[1]),
        },
        # rows = true [negative, positive], columns = predicted [negative, positive]
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def evaluate_checkpoint(
    checkpoint: Path,
    texts: list[str],
    labels: list[int],
    batch_size: int = 256,
) -> dict:
    model, payload = load_checkpoint(checkpoint)
    vocab = Vocab(payload["vocab"])
    dataset = ReviewDataset.from_texts(texts, labels, vocab, payload["max_len"])
    start = time.perf_counter()
    y_true, p_pos = predict_dataset(model, dataset, batch_size)
    elapsed = time.perf_counter() - start
    metrics = compute_metrics(y_true, p_pos)
    metrics["model_type"] = payload["model_type"]
    metrics["inference_reviews_per_second"] = float(len(texts) / elapsed)
    metrics["checkpoint"] = str(checkpoint)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["lstm", "bilstm"], required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--test-csv", type=Path, default=YELP_DIR / "test.csv")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint or MODELS_DIR / f"{args.model}.pt"
    texts, labels = read_yelp_csv(args.test_csv)
    metrics = evaluate_checkpoint(checkpoint, texts, labels)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    out = args.reports_dir / f"{args.model}_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
