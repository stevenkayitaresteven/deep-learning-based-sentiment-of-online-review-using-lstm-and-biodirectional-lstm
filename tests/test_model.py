import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from review_sentiment.data import pad_batch
from review_sentiment.model import (
    StackedLSTM,
    build_model,
    count_parameters,
    load_checkpoint,
    reverse_within_length,
    save_checkpoint,
)

from .conftest import train_tiny_model


@pytest.mark.parametrize("model_type", ["lstm", "bilstm"])
def test_forward_returns_one_logit_per_review(model_type):
    model = build_model(model_type, vocab_size=50, embed_dim=8, hidden_dim=8, num_layers=2)
    tokens, lengths = pad_batch([[2, 3, 4], [5], [6, 7]])
    assert model(tokens, lengths).shape == (3,)


def test_bilstm_is_bidirectional_and_larger():
    lstm = build_model("lstm", vocab_size=50, embed_dim=8, hidden_dim=8)
    bilstm = build_model("bilstm", vocab_size=50, embed_dim=8, hidden_dim=8)
    assert not lstm.encoder.bidirectional and bilstm.encoder.bidirectional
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


def test_reverse_within_length_keeps_padding_in_place():
    x = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]]).unsqueeze(-1)
    lengths = torch.tensor([3, 2])
    out = reverse_within_length(x, lengths).squeeze(-1)
    assert out.tolist() == [[3, 2, 1, 0], [5, 4, 0, 0]]
    assert torch.equal(reverse_within_length(reverse_within_length(x, lengths), lengths), x)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_stacked_lstm_matches_packed_nn_lstm(bidirectional):
    """The fast padded encoder must give exactly what nn.LSTM gives on packed sequences."""
    torch.manual_seed(0)
    ref = nn.LSTM(6, 5, num_layers=2, batch_first=True, bidirectional=bidirectional).eval()
    ours = StackedLSTM(6, 5, num_layers=2, dropout=0.0, bidirectional=bidirectional).eval()
    with torch.no_grad():
        for layer in range(2):
            pairs = [(ours.forward_layers[layer], "")]
            if bidirectional:
                pairs.append((ours.backward_layers[layer], "_reverse"))
            for module, suffix in pairs:
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(module, f"{name}_l0").copy_(getattr(ref, f"{name}_l{layer}{suffix}"))
    x = torch.randn(3, 7, 6)
    lengths = torch.tensor([7, 4, 1])
    for i, n in enumerate(lengths.tolist()):
        x[i, n:] = 0.0  # padding
    _, (h_n, _) = ref(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
    expected = torch.cat([h_n[-2], h_n[-1]], dim=1) if bidirectional else h_n[-1]
    assert torch.allclose(ours(x, lengths), expected, atol=1e-5)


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
