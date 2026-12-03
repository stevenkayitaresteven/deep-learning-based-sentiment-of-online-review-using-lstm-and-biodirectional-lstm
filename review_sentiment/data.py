"""Data pipeline: download, clean, tokenize, build a vocabulary, and batch reviews."""

from __future__ import annotations

import csv
import html
import random
import re
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import torch
from torch.utils.data import Dataset, Sampler

from .config import PAD_IDX, PAD_TOKEN, RAW_DIR, UNK_IDX, UNK_TOKEN, YELP_DIR, YELP_URL

# ---------------------------------------------------------------------------
# Text cleaning and tokenization
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Words (keeping contractions such as "don't" whole), numbers, and "!" / "?",
# which carry sentiment in reviews ("never again!!!").
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


def clean_text(text: str) -> str:
    """Normalise a raw review: unescape, strip markup and URLs, lowercase."""
    text = text.replace("\\n", " ").replace('\\"', '"')
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    return text.lower()


def tokenize(text: str) -> list[str]:
    """Split a review into lowercase word tokens."""
    return _TOKEN_RE.findall(clean_text(text))


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class Vocab:
    """Maps tokens to integer ids. Id 0 is padding, id 1 is unknown."""

    def __init__(self, itos: Sequence[str]):
        if list(itos[:2]) != [PAD_TOKEN, UNK_TOKEN]:
            raise ValueError("vocabulary must start with the <pad> and <unk> tokens")
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists: Iterable[list[str]], max_size: int, min_freq: int) -> "Vocab":
        counter: Counter[str] = Counter()
        for tokens in token_lists:
            counter.update(tokens)
        words = [w for w, c in counter.most_common() if c >= min_freq]
        return cls([PAD_TOKEN, UNK_TOKEN] + words[: max(0, max_size - 2)])

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str], max_len: int | None = None) -> list[int]:
        ids = [self.stoi.get(t, UNK_IDX) for t in tokens]
        if max_len is not None:
            ids = ids[:max_len]
        # An LSTM cannot run over an empty sequence, so empty reviews become <unk>.
        return ids or [UNK_IDX]


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------


def download_yelp(raw_dir: Path = RAW_DIR) -> Path:
    """Download and extract the Yelp Review Polarity dataset if it is missing."""
    target = raw_dir / YELP_DIR.name
    if (target / "train.csv").exists() and (target / "test.csv").exists():
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "yelp_review_polarity_csv.tgz"
    if not archive.exists():
        print(f"Downloading {YELP_URL} (~166 MB) ...", file=sys.stderr)
        urllib.request.urlretrieve(YELP_URL, archive)
    print(f"Extracting {archive} ...", file=sys.stderr)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(raw_dir, filter="data")
    return target


def read_yelp_csv(path: Path) -> tuple[list[str], list[int]]:
    """Read a Yelp polarity CSV. Returns texts and labels (0 = negative, 1 = positive)."""
    texts, labels = [], []
    csv.field_size_limit(10_000_000)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            labels.append(int(row[0]) - 1)
            texts.append(row[1])
    return texts, labels


def balanced_subset(
    texts: list[str], labels: list[int], n: int, seed: int
) -> tuple[list[str], list[int]]:
    """Draw ``n`` examples with an equal number from each class (n <= 0 keeps all)."""
    if n <= 0 or n >= len(texts):
        return texts, labels
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for i, y in enumerate(labels):
        by_class.setdefault(y, []).append(i)
    per_class = n // len(by_class)
    chosen: list[int] = []
    for idxs in by_class.values():
        chosen.extend(rng.sample(idxs, min(per_class, len(idxs))))
    rng.shuffle(chosen)
    return [texts[i] for i in chosen], [labels[i] for i in chosen]


# ---------------------------------------------------------------------------
# PyTorch dataset, sampler and collate function
# ---------------------------------------------------------------------------


class ReviewDataset(Dataset):
    """Holds pre-encoded reviews as lists of token ids."""

    def __init__(self, encoded: list[list[int]], labels: list[int]):
        if len(encoded) != len(labels):
            raise ValueError("encoded reviews and labels must have the same length")
        self.encoded = encoded
        self.labels = labels

    @classmethod
    def from_texts(
        cls, texts: Sequence[str], labels: Sequence[int], vocab: Vocab, max_len: int
    ) -> "ReviewDataset":
        return cls([vocab.encode(tokenize(t), max_len) for t in texts], list(labels))

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.encoded[idx], self.labels[idx]

    @property
    def lengths(self) -> list[int]:
        return [len(x) for x in self.encoded]


class BucketBatchSampler(Sampler[list[int]]):
    """Groups reviews of similar length into the same batch.

    Reviews vary from a few words to hundreds. Sorting inside large shuffled
    pools keeps batches random between epochs while cutting padding, which
    makes LSTM training on CPU several times faster.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        pool_factor: int = 50,
        seed: int = 0,
    ):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool_size = batch_size * pool_factor
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[list[int]]:
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        if self.shuffle:
            rng.shuffle(indices)
        batches = []
        for start in range(0, len(indices), self.pool_size):
            pool = sorted(indices[start : start + self.pool_size], key=lambda i: self.lengths[i])
            batches.extend(pool[i : i + self.batch_size] for i in range(0, len(pool), self.batch_size))
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


# Padded batch lengths are rounded up to a multiple of this. The model ignores padding
# exactly, and with few distinct shapes PyTorch's CPU LSTM kernel (oneDNN) can reuse
# the kernels it has already built instead of building one for every length.
PAD_MULTIPLE = 16


def pad_batch(
    sequences: Sequence[Sequence[int]], multiple: int = PAD_MULTIPLE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token id sequences. Returns (tokens [B, T], lengths [B])."""
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    width = int(lengths.max())
    width = -(-width // multiple) * multiple if multiple > 1 else width
    tokens = torch.full((len(sequences), width), PAD_IDX, dtype=torch.long)
    for i, seq in enumerate(sequences):
        tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return tokens, lengths


def collate_reviews(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences, labels = zip(*batch)
    tokens, lengths = pad_batch(sequences)
    return tokens, lengths, torch.tensor(labels, dtype=torch.float32)
