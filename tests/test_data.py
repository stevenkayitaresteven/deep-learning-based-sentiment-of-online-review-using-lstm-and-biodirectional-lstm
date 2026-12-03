import pytest

from review_sentiment.config import PAD_IDX, UNK_IDX
from review_sentiment.data import (
    BucketBatchSampler,
    ReviewDataset,
    Vocab,
    balanced_subset,
    clean_text,
    collate_reviews,
    pad_batch,
    tokenize,
)


def test_clean_text_handles_escapes_html_and_urls():
    raw = 'Great food!\\nVisit <b>us</b> at https://example.com &amp; enjoy'
    cleaned = clean_text(raw)
    assert "\\n" not in cleaned and "<b>" not in cleaned and "example.com" not in cleaned
    assert "&" in cleaned and cleaned == cleaned.lower()


def test_tokenize_keeps_contractions_and_exclamations():
    assert tokenize("I DON'T like it!!") == ["i", "don't", "like", "it", "!", "!"]
    assert tokenize("Didn’t work?") == ["didn't", "work", "?"]


def test_vocab_build_and_encode():
    vocab = Vocab.build([["good", "food"], ["good", "bad"]], max_size=10, min_freq=2)
    assert vocab.itos[:3] == ["<pad>", "<unk>", "good"]
    assert vocab.encode(["good", "unseen"]) == [2, UNK_IDX]
    assert vocab.encode([]) == [UNK_IDX], "empty reviews must still have length >= 1"
    assert vocab.encode(["good"] * 10, max_len=3) == [2, 2, 2]


def test_vocab_respects_max_size():
    vocab = Vocab.build([list("abcdefgh")], max_size=5, min_freq=1)
    assert len(vocab) == 5


def test_vocab_rejects_bad_specials():
    with pytest.raises(ValueError):
        Vocab(["a", "b"])


def test_balanced_subset_is_balanced_and_deterministic():
    texts = [f"t{i}" for i in range(100)]
    labels = [0] * 80 + [1] * 20
    t1, y1 = balanced_subset(texts, labels, 30, seed=1)
    t2, y2 = balanced_subset(texts, labels, 30, seed=1)
    assert (t1, y1) == (t2, y2)
    assert y1.count(0) == y1.count(1) == 15


def test_bucket_sampler_yields_every_index_once():
    lengths = [5, 1, 9, 3, 7, 2, 8, 4, 6, 10, 11]
    sampler = BucketBatchSampler(lengths, batch_size=3, shuffle=True, pool_factor=2)
    batches = list(sampler)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(lengths)))
    assert len(batches) == len(sampler)
    assert all(len(b) <= 3 for b in batches)


def test_pad_batch_and_collate():
    tokens, lengths = pad_batch([[5, 6, 7], [8]], multiple=1)
    assert tokens.tolist() == [[5, 6, 7], [8, PAD_IDX, PAD_IDX]]
    assert lengths.tolist() == [3, 1]
    tokens, _ = pad_batch([[5, 6, 7], [8]], multiple=4)
    assert tokens.tolist() == [[5, 6, 7, PAD_IDX], [8, PAD_IDX, PAD_IDX, PAD_IDX]]
    ds = ReviewDataset([[5, 6], [7]], [1, 0])
    x, l, y = collate_reviews([ds[0], ds[1]])
    assert x.shape == (2, 16) and l.tolist() == [2, 1] and y.tolist() == [1.0, 0.0]
