"""Web app: customers post reviews, the LSTM/BiLSTM labels them, bad reviews are shown first.

Run:
    uvicorn app.main:app --reload
then open http://127.0.0.1:8000  (interactive API docs at /docs).

Environment variables:
    MODELS_DIR       folder holding lstm.pt / bilstm.pt   (default: models/)
    REVIEWS_DB       SQLite file storing posted reviews    (default: data/reviews.db)
    SEED_REVIEWS     CSV used to fill an empty database    (default: data/sample_reviews.csv)
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from review_sentiment.config import DATA_DIR, MODEL_TYPES, MODELS_DIR, REPORTS_DIR
from review_sentiment.predictor import ReviewSentimentPredictor
from review_sentiment.ranking import summarize

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_REVIEW_CHARS = 5000
MAX_BATCH = 500


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


class ReviewStore:
    """Tiny SQLite-backed store for customer reviews."""

    def __init__(self, db_path: Path | str):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS reviews (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       author TEXT NOT NULL,
                       text TEXT NOT NULL,
                       created_at TEXT NOT NULL
                   )"""
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]

    def add(self, author: str, text: str, created_at: str | None = None) -> dict:
        created_at = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO reviews (author, text, created_at) VALUES (?, ?, ?)", (author, text, created_at)
            )
            self._conn.commit()
            return {"id": cur.lastrowid, "author": author, "text": text, "created_at": created_at}

    def all(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT id, author, text, created_at FROM reviews ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def seed_from_csv(self, csv_path: Path) -> int:
        if self.count() > 0 or not csv_path.exists():
            return 0
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            self.add(r.get("author") or "Anonymous", r["review"], r.get("created_at") or None)
        return len(rows)


# ---------------------------------------------------------------------------
# API schemas
# ---------------------------------------------------------------------------

ModelName = Literal["lstm", "bilstm"]


class NewReview(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_REVIEW_CHARS, description="The review text")
    author: str = Field("Anonymous", max_length=80)
    model: ModelName = "bilstm"

    @field_validator("text", "author")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class AnalyzeRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)
    model: ModelName = "bilstm"
    threshold: float = Field(0.5, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def _model_metrics(reports_dir: Path, name: str) -> dict | None:
    path = reports_dir / f"{name}_metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    return {
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "roc_auc": m["roc_auc"],
        "negative_recall": m["negative"]["recall"],
        "n_test_reviews": m["n_reviews"],
    }


def create_app(
    models_dir: Path | str | None = None,
    db_path: Path | str | None = None,
    seed_csv: Path | str | None = None,
    reports_dir: Path | str | None = None,
) -> FastAPI:
    models_dir = Path(models_dir or os.environ.get("MODELS_DIR", MODELS_DIR))
    db_path = db_path or os.environ.get("REVIEWS_DB", DATA_DIR / "reviews.db")
    seed_csv = Path(seed_csv or os.environ.get("SEED_REVIEWS", DATA_DIR / "sample_reviews.csv"))
    reports_dir = Path(reports_dir or REPORTS_DIR)

    predictors: dict[str, ReviewSentimentPredictor] = {}
    for name in MODEL_TYPES:
        path = models_dir / f"{name}.pt"
        if path.exists():
            predictors[name] = ReviewSentimentPredictor.from_checkpoint(path)
    if not predictors:
        raise RuntimeError(
            f"No trained model found in {models_dir}. Train one first: python -m review_sentiment.train --model bilstm"
        )

    store = ReviewStore(db_path)
    store.seed_from_csv(seed_csv)

    app = FastAPI(
        title="Online Review Sentiment API",
        description="LSTM / BiLSTM sentiment analysis of customer reviews. Negative reviews are ranked first.",
        version="1.0.0",
    )

    def get_predictor(name: str) -> ReviewSentimentPredictor:
        if name not in predictors:
            raise HTTPException(404, f"Model {name!r} is not available. Available: {sorted(predictors)}")
        return predictors[name]

    def serialize(r, include_rank: bool = True) -> dict:
        d = {
            **(r.meta or {}),
            "text": r.text,
            "sentiment": r.label,
            "p_negative": round(r.p_negative, 4),
            "p_positive": round(r.p_positive, 4),
            "confidence": round(r.confidence, 4),
        }
        if include_rank:
            d["rank"] = r.rank
        return d

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "models": sorted(predictors), "reviews": store.count()}

    @app.get("/api/models")
    def list_models() -> list[dict]:
        return [
            {
                "name": name,
                "display_name": "BiLSTM" if name == "bilstm" else "LSTM",
                "available": name in predictors,
                "test_metrics": _model_metrics(reports_dir, name),
            }
            for name in MODEL_TYPES
        ]

    @app.get("/api/reviews")
    def list_reviews(
        model: ModelName = "bilstm",
        sentiment: Literal["all", "negative", "positive"] = "all",
        threshold: float = Query(0.5, ge=0.0, le=1.0),
    ) -> dict:
        """All stored reviews, labelled and ranked with the bad reviews first."""
        predictor = get_predictor(model)
        rows = store.all()
        ranked = predictor.rank(
            [r["text"] for r in rows],
            threshold,
            metas=[{"id": r["id"], "author": r["author"], "created_at": r["created_at"]} for r in rows],
        )
        summary = summarize(ranked)
        if sentiment != "all":
            ranked = [r for r in ranked if r.label == sentiment]
        return {"model": model, "summary": summary, "reviews": [serialize(r) for r in ranked]}

    @app.post("/api/reviews", status_code=201)
    def add_review(review: NewReview) -> dict:
        """Store a customer's review and return its predicted sentiment."""
        if not review.text:
            raise HTTPException(422, "Review text is empty")
        predictor = get_predictor(review.model)
        saved = store.add(review.author or "Anonymous", review.text)
        [pred] = predictor.predict([review.text])
        pred.meta = {"id": saved["id"], "author": saved["author"], "created_at": saved["created_at"]}
        return {"model": review.model, "review": serialize(pred, include_rank=False)}

    @app.post("/api/analyze")
    def analyze(request: AnalyzeRequest) -> dict:
        """Classify and rank a batch of reviews without storing them (bad reviews first)."""
        texts = [t[:MAX_REVIEW_CHARS] for t in request.texts]
        ranked = get_predictor(request.model).rank(texts, request.threshold)
        return {"model": request.model, "summary": summarize(ranked), "reviews": [serialize(r) for r in ranked]}

    return app


# `uvicorn app.main:app` serves this instance. Tests set REVIEW_APP_NO_AUTOLOAD=1 and
# call create_app() themselves with a temporary model and database.
app = None if os.environ.get("REVIEW_APP_NO_AUTOLOAD") == "1" else create_app()
