"""LSTM and bidirectional LSTM review classifiers, plus checkpoint helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .config import PAD_IDX, ModelConfig


class SentimentRNN(nn.Module):
    """Embedding -> (Bi)LSTM -> final hidden state -> linear -> sentiment logit.

    * ``bidirectional=False``: a standard LSTM reads the review left to right;
      its last hidden state summarises the whole review.
    * ``bidirectional=True``: a second LSTM reads the review right to left.
      The two final states are concatenated, so the classifier sees context
      from both ends (e.g. "not bad at all" vs. "bad, not at all good").

    The single output logit is the log-odds that the review is positive;
    ``sigmoid(logit)`` gives P(positive) and ``1 - sigmoid(logit)`` P(negative).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(
            input_size=config.embed_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )
        self.dropout = nn.Dropout(config.dropout)
        directions = 2 if config.bidirectional else 1
        self.classifier = nn.Linear(config.hidden_dim * directions, 1)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T] padded ids; lengths: [B] true lengths. Returns logits [B]."""
        embedded = self.dropout(self.embedding(tokens))
        # Packing lets the LSTM skip padding, so h_n is the state at each review's real end.
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        # h_n: [num_layers * directions, B, hidden]; the last layer's states are at the end.
        if self.config.bidirectional:
            summary = torch.cat([h_n[-2], h_n[-1]], dim=1)  # forward and backward final states
        else:
            summary = h_n[-1]
        return self.classifier(self.dropout(summary)).squeeze(-1)


def build_model(model_type: str, vocab_size: int, **kwargs) -> SentimentRNN:
    if model_type not in ("lstm", "bilstm"):
        raise ValueError(f"model_type must be 'lstm' or 'bilstm', got {model_type!r}")
    config = ModelConfig(vocab_size=vocab_size, bidirectional=model_type == "bilstm", **kwargs)
    return SentimentRNN(config)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    path: Path,
    model: SentimentRNN,
    vocab_itos: list[str],
    model_type: str,
    max_len: int,
    extra: dict | None = None,
) -> None:
    """Save weights, architecture, vocabulary and metadata in one self-contained file.

    Floating-point weights are stored in float16 to halve the file size; they
    are cast back to float32 on load. The accuracy difference is negligible.
    """
    state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    payload = {
        "model_type": model_type,
        "model_config": model.config.to_dict(),
        "state_dict": state,
        "vocab": list(vocab_itos),
        "max_len": int(max_len),
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[SentimentRNN, dict]:
    """Load a checkpoint written by :func:`save_checkpoint`. Returns (model, payload)."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = SentimentRNN(ModelConfig(**payload["model_config"]))
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["state_dict"].items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return model, payload
