"""Rank a file of reviews so the negative (bad) ones come first.

Usage:
    # a CSV with a column of review text
    python -m review_sentiment.rank data/sample_reviews.csv --text-column review --output ranked.csv

    # a plain text file with one review per line
    python -m review_sentiment.rank reviews.txt --model lstm

    # reviews given directly on the command line
    python -m review_sentiment.rank --text "Loved it!" --text "Never coming back."

The output keeps every original column and adds: rank, sentiment, p_negative,
p_positive, confidence. Row 1 is the most clearly negative review.
"""

from __future__ import annotations

import argparse
import csv
import sys
import textwrap
from pathlib import Path

from .config import MODELS_DIR
from .predictor import ReviewSentimentPredictor
from .ranking import summarize

OUTPUT_COLUMNS = ["rank", "sentiment", "p_negative", "p_positive", "confidence"]


def read_reviews(path: Path, text_column: str | None) -> tuple[list[str], list[dict], list[str]]:
    """Return (texts, original rows, original column names)."""
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            columns = list(reader.fieldnames or [])
            rows = list(reader)
        if text_column is None:
            guesses = [c for c in columns if c.lower() in {"review", "text", "review_text", "comment", "body"}]
            if not guesses:
                raise SystemExit(f"Pass --text-column; could not guess it from columns {columns}")
            text_column = guesses[0]
        if text_column not in columns:
            raise SystemExit(f"Column {text_column!r} not found. Columns: {columns}")
        return [r[text_column] or "" for r in rows], rows, columns
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines, [{"review": line} for line in lines], ["review"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", type=Path, help="CSV or TXT file of reviews")
    parser.add_argument("--text", action="append", default=[], help="a review (repeatable)")
    parser.add_argument("--text-column", default=None, help="CSV column holding the review text")
    parser.add_argument("--model", choices=["lstm", "bilstm"], default="bilstm")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--threshold", type=float, default=0.5, help="P(negative) at or above this = negative")
    parser.add_argument("--output", type=Path, default=None, help="write the ranked reviews to this CSV")
    args = parser.parse_args(argv)

    if args.input is None and not args.text:
        parser.error("give an input file or at least one --text")
    if args.input is not None:
        texts, rows, columns = read_reviews(args.input, args.text_column)
    else:
        texts = args.text
        rows, columns = [{"review": t} for t in texts], ["review"]

    predictor = ReviewSentimentPredictor.from_name(args.model, args.models_dir)
    ranked = predictor.rank(texts, args.threshold, metas=rows)
    stats = summarize(ranked)

    print(
        f"{stats['total']} reviews ranked with the {args.model.upper()} model: "
        f"{stats['negative']} negative, {stats['positive']} positive (bad reviews first)\n"
    )
    for r in ranked:
        tag = "NEGATIVE" if r.label == "negative" else "positive"
        snippet = textwrap.shorten(r.text.replace("\n", " "), width=90, placeholder=" ...")
        print(f"{r.rank:>3}. [{tag:<8} {r.confidence:6.1%}]  {snippet}")

    if args.output is not None:
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS + [c for c in columns if c not in OUTPUT_COLUMNS])
            writer.writeheader()
            for r in ranked:
                writer.writerow(
                    {
                        **(r.meta or {}),
                        "rank": r.rank,
                        "sentiment": r.label,
                        "p_negative": f"{r.p_negative:.4f}",
                        "p_positive": f"{r.p_positive:.4f}",
                        "confidence": f"{r.confidence:.4f}",
                    }
                )
        print(f"\nSaved ranked reviews to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
