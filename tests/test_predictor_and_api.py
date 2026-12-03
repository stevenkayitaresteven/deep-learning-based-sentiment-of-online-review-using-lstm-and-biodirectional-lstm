import csv

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from review_sentiment.predictor import ReviewSentimentPredictor
from review_sentiment.rank import main as rank_main

GOOD = "the staff was great and friendly"
BAD = "the food was cold and the service awful"
GOOD2 = "really amazing place and delicious food"
BAD2 = "worst place very dirty and rude staff"


@pytest.fixture()
def predictor(tiny_models_dir):
    return ReviewSentimentPredictor.from_name("bilstm", tiny_models_dir)


def test_predict_keeps_input_order(predictor):
    preds = predictor.predict([GOOD, BAD, GOOD2])
    assert [p.text for p in preds] == [GOOD, BAD, GOOD2]
    assert [p.label for p in preds] == ["positive", "negative", "positive"]


def test_rank_puts_negative_reviews_on_top(predictor):
    ranked = predictor.rank([GOOD, BAD, GOOD2, BAD2])
    assert {r.text for r in ranked[:2]} == {BAD, BAD2}
    assert all(r.label == "negative" for r in ranked[:2])
    assert ranked[0].p_negative >= ranked[1].p_negative >= ranked[2].p_negative >= ranked[3].p_negative


def test_empty_and_odd_inputs(predictor):
    assert predictor.rank([]) == []
    preds = predictor.predict(["", "!!!", "zzzz unknown words"])
    assert len(preds) == 3 and all(0.0 <= p.p_negative <= 1.0 for p in preds)


def test_rank_cli_writes_ranked_csv(tiny_models_dir, tmp_path, capsys):
    src = tmp_path / "in.csv"
    with open(src, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "review"])
        w.writerows([[1, GOOD], [2, BAD], [3, GOOD2]])
    out = tmp_path / "out.csv"
    rank_main([str(src), "--models-dir", str(tiny_models_dir), "--output", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert rows[0]["id"] == "2" and rows[0]["sentiment"] == "negative" and rows[0]["rank"] == "1"
    assert "1 negative, 2 positive" in capsys.readouterr().out


@pytest.fixture()
def client(tiny_models_dir, tmp_path):
    seed = tmp_path / "seed.csv"
    with open(seed, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["author", "review", "created_at"])
        w.writerows([["A", GOOD, ""], ["B", BAD, ""], ["C", GOOD2, ""], ["D", BAD2, ""]])
    app = create_app(models_dir=tiny_models_dir, db_path=tmp_path / "r.db", seed_csv=seed, reports_dir=tmp_path)
    return TestClient(app)


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok", "models": ["bilstm"], "reviews": 4}
    models = {m["name"]: m for m in client.get("/api/models").json()}
    assert models["bilstm"]["available"] and not models["lstm"]["available"]


def test_reviews_endpoint_ranks_bad_first(client):
    data = client.get("/api/reviews").json()
    assert data["summary"] == {"total": 4, "negative": 2, "positive": 2, "negative_share": 0.5}
    labels = [r["sentiment"] for r in data["reviews"]]
    assert labels == ["negative", "negative", "positive", "positive"]
    p_neg = [r["p_negative"] for r in data["reviews"]]
    assert p_neg == sorted(p_neg, reverse=True)
    assert [r["rank"] for r in data["reviews"]] == [1, 2, 3, 4]
    assert {r["author"] for r in data["reviews"][:2]} == {"B", "D"}


def test_reviews_filter(client):
    data = client.get("/api/reviews", params={"sentiment": "negative"}).json()
    assert len(data["reviews"]) == 2 and data["summary"]["total"] == 4


def test_post_review_is_classified_and_ranked_above_positives(client):
    res = client.post("/api/reviews", json={"text": "awful terrible disgusting food", "author": "Zed"})
    assert res.status_code == 201
    review = res.json()["review"]
    assert review["sentiment"] == "negative" and review["author"] == "Zed" and review["id"] == 5
    ranked = client.get("/api/reviews").json()["reviews"]
    position = next(i for i, r in enumerate(ranked) if r["id"] == 5)
    first_positive = next(i for i, r in enumerate(ranked) if r["sentiment"] == "positive")
    assert position < first_positive


def test_post_review_validation(client):
    assert client.post("/api/reviews", json={"text": ""}).status_code == 422
    assert client.post("/api/reviews", json={"text": "   "}).status_code == 422
    assert client.post("/api/reviews", json={"text": "ok", "model": "gru"}).status_code == 422


def test_missing_model_returns_404(client):
    assert client.get("/api/reviews", params={"model": "lstm"}).status_code == 404


def test_analyze_does_not_store(client):
    res = client.post("/api/analyze", json={"texts": [GOOD, BAD]})
    data = res.json()
    assert [r["text"] for r in data["reviews"]] == [BAD, GOOD]
    assert client.get("/health").json()["reviews"] == 4


def test_index_page_served(client):
    res = client.get("/")
    assert res.status_code == 200 and "Review Radar" in res.text
