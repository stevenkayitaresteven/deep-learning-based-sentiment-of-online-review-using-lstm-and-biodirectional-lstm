"""Compare the trained LSTM and BiLSTM: writes a markdown table and figures.

Usage:
    python -m review_sentiment.compare

Reads reports/<model>_metrics.json and reports/<model>_history.json and writes
reports/comparison.md, reports/training_curves.png and reports/confusion_matrices.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .config import MODEL_TYPES, REPORTS_DIR  # noqa: E402

# Chart tokens (light surface). Series colours are fixed per model, never by rank.
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = {"lstm": "#257de0", "bilstm": "#f47230"}
NAMES = {"lstm": "LSTM", "bilstm": "BiLSTM"}
# Single-hue sequential ramp (blue, light -> dark) for the confusion matrices.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def load_reports(reports_dir: Path) -> tuple[dict, dict]:
    metrics, history = {}, {}
    for m in MODEL_TYPES:
        mp, hp = reports_dir / f"{m}_metrics.json", reports_dir / f"{m}_history.json"
        if mp.exists():
            metrics[m] = json.loads(mp.read_text())
        if hp.exists():
            history[m] = json.loads(hp.read_text())
    return metrics, history


def _style_axes(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def plot_training_curves(history: dict, out: Path) -> None:
    """Two small multiples (validation accuracy, training loss) sharing the epoch axis."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [("val_acc", "Validation accuracy", "{:.1%}"), ("train_loss", "Training loss", "{:.3f}")]
    for ax, (key, title, fmt) in zip(axes, panels):
        ends = []
        for m, rows in history.items():
            epochs = [r["epoch"] for r in rows]
            values = [r[key] for r in rows]
            ax.plot(
                epochs, values, color=SERIES[m], linewidth=2, solid_capstyle="round",
                marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=NAMES[m],
            )
            ends.append((m, epochs[-1], values[-1]))
        # Direct labels at the line ends, but only when they cannot collide; when the
        # lines finish close together the legend alone carries identity.
        all_values = [r[key] for rows in history.values() for r in rows]
        span = (max(all_values) - min(all_values)) or 1.0
        end_values = sorted(v for _, _, v in ends)
        separated = all(b - a > 0.08 * span for a, b in zip(end_values, end_values[1:]))
        if separated:
            for m, x, v in ends:
                ax.annotate(
                    f"{NAMES[m]} {fmt.format(v)}", (x, v),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK,
                )
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
        ax.set_xlabel("Epoch")
        all_epochs = sorted({r["epoch"] for rows in history.values() for r in rows})
        ax.set_xticks(all_epochs)
        ax.set_xlim(min(all_epochs) - 0.2, max(all_epochs) + 1.1)
        if key == "val_acc":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        _style_axes(ax)
    for ax in axes:  # each panel is read on its own, so each carries the legend
        ax.legend(frameon=False, loc="lower right" if ax is axes[0] else "upper right", labelcolor=INK_SECONDARY)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _relative_luminance(hex_color: str) -> float:
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def plot_confusion_matrices(metrics: dict, out: Path) -> None:
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.0), squeeze=False)
    labels = ["Negative", "Positive"]
    for ax, (m, met) in zip(axes[0], metrics.items()):
        cm = met["confusion_matrix"]
        row_share = [[v / sum(row) for v in row] for row in cm]  # share of each true class
        ax.imshow(row_share, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                rgba = cmap(row_share[i][j])
                fill = "#{:02x}{:02x}{:02x}".format(*(int(c * 255) for c in rgba[:3]))
                text_color = "#ffffff" if _relative_luminance(fill) < 0.4 else "#0b0b0b"
                ax.text(j, i, f"{row_share[i][j]:.1%}\n{cm[i][j]:,}", ha="center", va="center",
                        color=text_color, fontsize=11)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{NAMES[m]}  ·  accuracy {met['accuracy']:.1%}", loc="left", fontsize=11, color=INK, pad=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # 2px surface gap between cells
        for k in (0.5,):
            ax.axhline(k, color=SURFACE, linewidth=2)
            ax.axvline(k, color=SURFACE, linewidth=2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def markdown_table(metrics: dict) -> str:
    rows = [
        ("Test accuracy", lambda m: f"{m['accuracy']:.2%}"),
        ("Macro F1", lambda m: f"{m['macro_f1']:.4f}"),
        ("ROC-AUC", lambda m: f"{m['roc_auc']:.4f}"),
        ("Negative-review precision", lambda m: f"{m['negative']['precision']:.2%}"),
        ("Negative-review recall", lambda m: f"{m['negative']['recall']:.2%}"),
        ("Negative-first ranking AP", lambda m: f"{m['negative_ranking_average_precision']:.4f}"),
        ("Trainable parameters", lambda m: f"{m.get('trainable_parameters', 0):,}"),
        ("Epochs run", lambda m: str(m.get("epochs_run", "-"))),
        ("Training time (CPU)", lambda m: f"{m.get('training_minutes', 0):.1f} min"),
        ("Inference speed", lambda m: f"{m['inference_reviews_per_second']:,.0f} reviews/s"),
    ]
    models = list(metrics)
    lines = ["| Metric | " + " | ".join(NAMES[m] for m in models) + " |",
             "|---|" + "---:|" * len(models)]
    for name, fn in rows:
        lines.append(f"| {name} | " + " | ".join(fn(metrics[m]) for m in models) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)
    metrics, history = load_reports(args.reports_dir)
    if not metrics:
        raise SystemExit(f"No *_metrics.json in {args.reports_dir}; train a model first.")

    if history:
        plot_training_curves(history, args.reports_dir / "training_curves.png")
    plot_confusion_matrices(metrics, args.reports_dir / "confusion_matrices.png")

    n_test = next(iter(metrics.values()))["n_reviews"]
    table = markdown_table(metrics)
    md = (
        "# LSTM vs BiLSTM on Yelp reviews\n\n"
        f"Scores on {n_test:,} held-out Yelp test reviews the models never saw during training.\n\n"
        f"{table}\n\n"
        "*Negative-first ranking AP* is the average precision of sorting reviews by P(negative): "
        "1.0 would mean every truly bad review is ranked above every good one.\n\n"
        "![Training curves](training_curves.png)\n\n"
        "![Confusion matrices](confusion_matrices.png)\n"
    )
    out = args.reports_dir / "comparison.md"
    out.write_text(md)
    print(table)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
