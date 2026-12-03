"""LSTM and bidirectional LSTM review classifiers, plus checkpoint helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .config import PAD_IDX, ModelConfig


def reverse_within_length(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse the real (unpadded) part of each sequence and leave padding at the end.

    x: [B, T, D] right-padded batch. Review "a b c <pad>" becomes "c b a <pad>".
    Applying it twice gives back the original batch.
    """
    batch, steps = x.shape[:2]
    positions = torch.arange(steps, device=x.device).unsqueeze(0).expand(batch, steps)
    mirrored = lengths.to(x.device).unsqueeze(1) - 1 - positions
    index = torch.where(mirrored >= 0, mirrored, positions)
    return x.gather(1, index.unsqueeze(-1).expand_as(x))


class StackedLSTM(nn.Module):
    """A stack of LSTM layers, one or two directions, over right-padded batches.

    Why not ``nn.LSTM(bidirectional=True)`` on a ``PackedSequence``? On CPU,
    packed sequences of different lengths skip PyTorch's fast (oneDNN) LSTM kernel
    and run about 13x slower. Instead each direction runs on a plain padded tensor:

    * the forward LSTM reads left to right; padding comes after the last real word,
      so the state at position ``length - 1`` never sees padding;
    * the backward LSTM reads each review reversed within its own length, so it
      also starts at the review's real last word and never sees padding.

    The result is identical to packing (a review scores the same alone or in a
    padded batch) but uses the fast kernel.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float, bidirectional: bool):
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        directions = 2 if bidirectional else 1
        self.forward_layers = nn.ModuleList()
        self.backward_layers = nn.ModuleList()
        for layer in range(num_layers):
            in_dim = input_dim if layer == 0 else hidden_dim * directions
            self.forward_layers.append(nn.LSTM(in_dim, hidden_dim, batch_first=True))
            if bidirectional:
                self.backward_layers.append(nn.LSTM(in_dim, hidden_dim, batch_first=True))
        self.between_layers = nn.Dropout(dropout)  # same placement as nn.LSTM's `dropout`

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D], lengths: [B]. Returns the final summary vector [B, hidden * directions]."""
        for layer in range(self.num_layers):
            if layer > 0:
                x = self.between_layers(x)
            out_fwd, _ = self.forward_layers[layer](x)
            if self.bidirectional:
                out_bwd, _ = self.backward_layers[layer](reverse_within_length(x, lengths))
                out_bwd = reverse_within_length(out_bwd, lengths)  # re-align with the original word order
                x = torch.cat([out_fwd, out_bwd], dim=-1)
            else:
                x = out_fwd
        last = (lengths.to(x.device) - 1).clamp(min=0)
        rows = torch.arange(x.size(0), device=x.device)
        h_forward = out_fwd[rows, last]  # after reading the whole review left to right
        if not self.bidirectional:
            return h_forward
        h_backward = out_bwd[:, 0]  # after reading the whole review right to left
        return torch.cat([h_forward, h_backward], dim=-1)


class SentimentRNN(nn.Module):
    """Embedding -> (Bi)LSTM -> final hidden state(s) -> linear -> sentiment logit.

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
        self.encoder = StackedLSTM(
            input_dim=config.embed_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            bidirectional=config.bidirectional,
        )
        self.dropout = nn.Dropout(config.dropout)
        directions = 2 if config.bidirectional else 1
        self.classifier = nn.Linear(config.hidden_dim * directions, 1)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T] right-padded ids; lengths: [B] true lengths. Returns logits [B]."""
        embedded = self.dropout(self.embedding(tokens))
        summary = self.encoder(embedded, lengths)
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
