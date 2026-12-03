import pytest
import torch

from review_sentiment.data import pad_batch
from review_sentiment.model import build_model, count_parameters, load_checkpoint, save_checkpoint

from .conftest import train_tiny_model


@pytest.mark.parametrize("model_type", ["lstm", "bilstm"])
def test_forward_returns_one_logit_per_review(model_type):
    model = build_model(model_type, vocab_size=50, embed_dim=8, hidden_dim=8, num_layers=2)
    tokens, lengths = pad_batch([[2, 3, 4], [5], [6, 7]])
    assert model(tokens, lengths).shape == (3,)


def test_bilstm_is_bidirectional_and_larger():
    lstm = build_model("lstm", vocab_size=50, embed_dim=8, hidden_dim=8)
    bilstm = build_model("bilstm", vocab_size=50, embed_dim=8, hidden_dim=8)
    assert not lstm.lstm.bidirectional and bilstm.lstm.bidirectional
    assert bilstm.classifier.in_features == 2 * lstm.classifier.in_features
    assert count_parameters(bilstm) > count_parameters(lstm)


def test_unknown_model_type_rejected():
    with pytest.raises(ValueError):
        build_model("gru", vocab_size=10)


@pytest.mark.parametrize("model_type", ["lstm", "bilstm"])
def test_padding_does_not_change_prediction(model_type):
    """Packed sequences must ignore padding: a review scores the same alone or in a padded batch."""
    torch.manual_seed(0)
    model = build_model(model_type, vocab_size=50, embed_dim=8, hidden_dim=8, num_layers=2).eval()
    short = [3, 4, 5]
    alone = model(*pad_batch([short]))
    padded = model(*pad_batch([short, list(range(2, 20))]))
    assert torch.allclose(alone[0], padded[0], atol=1e-6)


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = build_model("bilstm", vocab_size=20, embed_dim=8, hidden_dim=8)
    itos = ["<pad>", "<unk>"] + [f"w{i}" for i in range(18)]
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, itos, "bilstm", max_len=64, extra={"note": "x"})
    loaded, payload = load_checkpoint(path)
    assert payload["vocab"] == itos and payload["max_len"] == 64 and payload["extra"] == {"note": "x"}
    assert payload["model_config"]["bidirectional"] is True
    model.eval()
    x, l = pad_batch([[2, 3, 4], [5, 6]])
    # Weights are stored as float16, so allow a small tolerance.
    assert torch.allclose(model(x, l), loaded(x, l), atol=1e-2)
    assert all(p.dtype == torch.float32 for p in loaded.parameters())


@pytest.mark.parametrize("model_type", ["lstm", "bilstm"])
def test_model_learns_sentiment_words(model_type):
    model, vocab = train_tiny_model(model_type)
    good = vocab.encode("the staff was great and friendly".split())
    bad = vocab.encode("the food was cold and awful".split())
    probs = torch.sigmoid(model(*pad_batch([good, bad])))
    assert probs[0] > 0.8 and probs[1] < 0.2
