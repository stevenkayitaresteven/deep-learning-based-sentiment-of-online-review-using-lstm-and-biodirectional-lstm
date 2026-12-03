"""Default paths and hyperparameters shared by training, evaluation and serving."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Yelp Review Polarity (Zhang, Zhao & LeCun, 2015): 560k train / 38k test reviews.
# Label 1 = negative (1-2 stars), label 2 = positive (4-5 stars).
YELP_URL = "https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz"
YELP_DIR = RAW_DIR / "yelp_review_polarity_csv"

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1

MODEL_TYPES = ("lstm", "bilstm")


@dataclass
class ModelConfig:
    """Architecture hyperparameters, stored inside every checkpoint."""

    vocab_size: int
    embed_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainConfig:
    """Training hyperparameters; every field can be overridden from the CLI."""

    model_type: str = "bilstm"
    train_samples: int = 100_000  # balanced subset of the 560k training reviews
    val_fraction: float = 0.1
    test_samples: int = 0  # 0 = the full 38k test set
    max_vocab: int = 25_000
    min_freq: int = 3
    max_len: int = 256  # tokens kept per review
    embed_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    batch_size: int = 128
    epochs: int = 3
    lr: float = 2e-3
    weight_decay: float = 0.0
    grad_clip: float = 5.0
    patience: int = 2  # early stopping on validation loss
    seed: int = 42
    num_threads: int = 0  # 0 = let PyTorch decide
    output_dir: str = field(default_factory=lambda: str(MODELS_DIR))
    reports_dir: str = field(default_factory=lambda: str(REPORTS_DIR))
