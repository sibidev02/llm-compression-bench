"""
visualizer.py — Generate comparison plots for compression benchmarks.

Produces publication-ready matplotlib figures saved to the results/ directory.
"""

import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Clean academic style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})
PALETTE = ["#2563EB", "#16A34A", "#DC2626", "#D97706", "#7C3AED"]


def plot_compression_comparison(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> str:
    """
    Multi-panel comparison: Model size, Perplexity, Accuracy, Throughput.

    Args:
        df: DataFrame with columns:
            method, size_mb, perplexity, accuracy_pct, tokens_per_second
        save_path: Override output path.

    Returns:
        Path to saved figure.
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("LLM Compression Benchmark", fontsize=14, fontweight="bold", y=1.02)

    methods = df["method"].tolist()
    colors = PALETTE[:len(methods)]

    metrics = [
        ("size_mb", "Model Size (MB)", "lower is better ↓", True),
        ("perplexity", "Perplexity", "lower is better ↓", True),
        ("accuracy_pct", "Accuracy (%)", "higher is better ↑", False),
        ("tokens_per_second", "Tokens / Second", "higher is better ↑", False),
    ]

    for ax, (col, label, subtitle, lower_better) in zip(axes, metrics):
        values = df[col].tolist()
        bars = ax.barh(methods, values, color=colors, height=0.55)

        # Highlight best
        best_idx = values.index(min(values) if lower_better else max(values))
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(1.5)

        ax.set_xlabel(label, fontsize=10)
        ax.set_title(subtitle, fontsize=8, color="gray")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda x, _: f"{x:.0f}" if x >= 10 else f"{x:.1f}"
        ))

        # Value labels
        for bar, val in zip(bars, values):
            ax.text(
                val + max(values) * 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=8
            )

    plt.tight_layout()
    path = save_path or str(RESULTS_DIR / "compression_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    print(f"[Visualizer] Saved → {path}")
    plt.close()
    return path


def plot_privacy_budget_curve(
    steps: list[int],
    epsilons: list[float],
    noise_multiplier: float,
    save_path: Optional[str] = None,
) -> str:
    """Privacy budget ε as a function of training steps."""
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(steps, epsilons, color=PALETTE[0], lw=2, marker="o", markersize=3)
    ax.fill_between(steps, epsilons, alpha=0.1, color=PALETTE[0])

    # Shade privacy levels
    ax.axhspan(0, 1, alpha=0.05, color="green", label="Strong (ε < 1)")
    ax.axhspan(1, 5, alpha=0.05, color="yellow", label="Moderate (ε 1–5)")
    ax.axhspan(5, max(epsilons) * 1.1, alpha=0.05, color="red", label="Weak (ε > 5)")

    ax.set_xlabel("Training Steps", fontsize=11)
    ax.set_ylabel("Privacy Budget ε (lower = more private)", fontsize=11)
    ax.set_title(
        f"Differential Privacy Budget (σ={noise_multiplier}, δ=1e-5)",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.set_ylim(0, max(epsilons) * 1.15)

    plt.tight_layout()
    path = save_path or str(RESULTS_DIR / "dp_budget_curve.png")
    plt.savefig(path, bbox_inches="tight")
    print(f"[Visualizer] Saved → {path}")
    plt.close()
    return path


def plot_noise_tradeoff(
    noise_values: list[float],
    epsilons: list[float],
    save_path: Optional[str] = None,
) -> str:
    """Show noise multiplier vs. privacy budget (ε) tradeoff."""
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(noise_values, epsilons, color=PALETTE[2], lw=2, marker="s", markersize=5)

    ax.set_xlabel("Noise Multiplier σ (higher = more noise = more private)", fontsize=11)
    ax.set_ylabel("Privacy Budget ε", fontsize=11)
    ax.set_title("Noise vs. Privacy Budget Tradeoff", fontsize=12, fontweight="bold")

    # Annotate recommended operating point
    rec_idx = next(
        (i for i, e in enumerate(epsilons) if e < 3.0), len(epsilons) - 1
    )
    ax.annotate(
        f"Recommended\n(σ={noise_values[rec_idx]}, ε={epsilons[rec_idx]:.1f})",
        xy=(noise_values[rec_idx], epsilons[rec_idx]),
        xytext=(noise_values[rec_idx] + 0.3, epsilons[rec_idx] + 0.5),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=9,
    )

    plt.tight_layout()
    path = save_path or str(RESULTS_DIR / "noise_tradeoff.png")
    plt.savefig(path, bbox_inches="tight")
    print(f"[Visualizer] Saved → {path}")
    plt.close()
    return path


def plot_pareto_frontier(
    df: pd.DataFrame,
    x_col: str = "size_mb",
    y_col: str = "accuracy_pct",
    save_path: Optional[str] = None,
) -> str:
    """
    Pareto frontier: accuracy vs. model size.
    Points on the frontier dominate all others.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for i, row in df.iterrows():
        ax.scatter(row[x_col], row[y_col], s=120, color=PALETTE[i % len(PALETTE)],
                   zorder=3, label=row["method"])
        ax.annotate(row["method"], (row[x_col], row[y_col]),
                    textcoords="offset points", xytext=(8, 4), fontsize=8)

    # Draw Pareto frontier
    pareto = _pareto_points(df[x_col].tolist(), df[y_col].tolist())
    if pareto:
        px, py = zip(*sorted(pareto))
        ax.step(px, py, where="post", color="gray", lw=1.5, ls="--",
                label="Pareto frontier")

    ax.set_xlabel("Model Size (MB) — lower is better", fontsize=11)
    ax.set_ylabel("Accuracy (%) — higher is better", fontsize=11)
    ax.set_title("Accuracy–Size Pareto Frontier", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = save_path or str(RESULTS_DIR / "pareto_frontier.png")
    plt.savefig(path, bbox_inches="tight")
    print(f"[Visualizer] Saved → {path}")
    plt.close()
    return path


def _pareto_points(sizes, accuracies):
    """Return (size, acc) pairs that are Pareto-optimal."""
    points = sorted(zip(sizes, accuracies), key=lambda p: p[0])
    frontier = []
    max_acc = -float("inf")
    for size, acc in reversed(points):
        if acc >= max_acc:
            frontier.append((size, acc))
            max_acc = acc
    return frontier
