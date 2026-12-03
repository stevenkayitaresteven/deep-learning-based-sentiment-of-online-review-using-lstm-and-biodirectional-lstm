"""Train an LSTM or BiLSTM sentiment classifier on Yelp reviews.

Usage:
    python -m review_sentiment.train --model lstm
    python -m review_sentiment.train --model bilstm --epochs 4 --train-samples 100000

Writes models/<model>.pt plus reports/<model>_history.json and
reports/<model>_metrics.json (scores on the held-out Yelp test set).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import MODEL_TYPES, TrainConfig
from .data import (
    BucketBatchSampler,
    ReviewDataset,
    Vocab,
    balanced_subset,
    collate_reviews,
    download_yelp,
    read_yelp_csv,
    tokenize,
)
from .evaluate import evaluate_checkpoint
from .model import build_model, count_parameters, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer=None, grad_clip: float = 5.0) -> tuple[float, float]:
    """One pass over ``loader``. Trains when an optimizer is given. Returns (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for tokens, lengths, labels in loader:
            logits = model(tokens, lengths)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                # LSTMs can have exploding gradients on long reviews; clipping keeps updates stable.
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += ((logits >= 0).float() == labels).sum().item()
            seen += labels.size(0)
    return total_loss / seen, correct / seen


def train(cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    if cfg.num_threads > 0:
        torch.set_num_threads(cfg.num_threads)
    output_dir, reports_dir = Path(cfg.output_dir), Path(cfg.reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -----------------------------------------------------------
    data_dir = download_yelp()
    texts, labels = read_yelp_csv(data_dir / "train.csv")
    texts, labels = balanced_subset(texts, labels, cfg.train_samples, cfg.seed)
    n_val = int(len(texts) * cfg.val_fraction)
    train_texts, train_labels = texts[n_val:], labels[n_val:]
    val_texts, val_labels = texts[:n_val], labels[:n_val]

    print(f"Tokenizing {len(train_texts):,} training and {len(val_texts):,} validation reviews ...")
    train_tokens = [tokenize(t) for t in train_texts]
    # The vocabulary comes from training reviews only, so validation/test words stay unseen.
    vocab = Vocab.build(train_tokens, cfg.max_vocab, cfg.min_freq)
    train_ds = ReviewDataset([vocab.encode(t, cfg.max_len) for t in train_tokens], train_labels)
    val_ds = ReviewDataset.from_texts(val_texts, val_labels, vocab, cfg.max_len)
    print(f"Vocabulary: {len(vocab):,} tokens")

    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(train_ds.lengths, cfg.batch_size, shuffle=True, seed=cfg.seed),
        collate_fn=collate_reviews,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=BucketBatchSampler(val_ds.lengths, cfg.batch_size * 2, shuffle=False),
        collate_fn=collate_reviews,
    )

    # ---- model ----------------------------------------------------------
    model = build_model(
        cfg.model_type,
        len(vocab),
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    )
    n_params = count_parameters(model)
    print(f"Model: {cfg.model_type.upper()}  ({n_params:,} trainable parameters)")
    print(model)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=0)

    checkpoint_path = output_dir / f"{cfg.model_type}.pt"
    history: list[dict] = []
    best_val_loss, bad_epochs = float("inf"), 0
    train_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, cfg.grad_clip)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)
        seconds = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": seconds,
            }
        )
        print(
            f"epoch {epoch}/{cfg.epochs}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}  ({seconds:.0f}s)",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss, bad_epochs = val_loss, 0
            save_checkpoint(
                checkpoint_path,
                model,
                vocab.itos,
                cfg.model_type,
                cfg.max_len,
                extra={"best_epoch": epoch, "val_loss": val_loss, "val_acc": val_acc},
            )
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"Early stopping: validation loss has not improved for {cfg.patience} epochs.")
                break

    total_minutes = (time.perf_counter() - train_start) / 60
    print(f"Training finished in {total_minutes:.1f} min. Best checkpoint: {checkpoint_path}")

    # ---- evaluation on the held-out test set ---------------------------
    test_texts, test_labels = read_yelp_csv(data_dir / "test.csv")
    if cfg.test_samples > 0:
        test_texts, test_labels = balanced_subset(test_texts, test_labels, cfg.test_samples, cfg.seed)
    print(f"Evaluating on {len(test_texts):,} unseen test reviews ...")
    metrics = evaluate_checkpoint(checkpoint_path, test_texts, test_labels)
    metrics.update(
        {
            "trainable_parameters": n_params,
            "training_minutes": total_minutes,
            "epochs_run": len(history),
            "train_reviews": len(train_ds),
            "val_reviews": len(val_ds),
            "config": asdict(cfg),
        }
    )

    (reports_dir / f"{cfg.model_type}_history.json").write_text(json.dumps(history, indent=2))
    (reports_dir / f"{cfg.model_type}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"TEST  accuracy {metrics['accuracy']:.4f}  macro-F1 {metrics['macro_f1']:.4f}  "
        f"ROC-AUC {metrics['roc_auc']:.4f}  negative recall {metrics['negative']['recall']:.4f}"
    )
    return metrics


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "model_type":
            parser.add_argument("--model", dest="model_type", choices=MODEL_TYPES, default=defaults.model_type)
        else:
            parser.add_argument(flag, dest=f.name, type=type(getattr(defaults, f.name)), default=getattr(defaults, f.name))
    return TrainConfig(**vars(parser.parse_args(argv)))


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
