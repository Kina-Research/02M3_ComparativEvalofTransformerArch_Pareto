"""Generate publication-quality figures directly from verified JSON results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import RESULTS_DIR, REPO_ROOT


def _load(rel_path: str) -> dict:
    with open(RESULTS_DIR / rel_path, encoding="utf-8") as f:
        return json.load(f)


def plot_pareto(out_dir: Path) -> Path:
    """Plot Macro-F1 vs. Mean Inference Latency (ms) Pareto frontier for NLU."""
    eff = _load("efficiency/efficiency_comparison.json")
    mbert = _load("sentiment/mbert_sentiment.json")
    bloomz = _load("sentiment/bloomz_sentiment.json")
    mt5 = _load("sentiment/mt5_sentiment.json")

    points = [
        ("Encoder-only\n(mBERT-Amharic)", eff["encoder_only"]["mean_latency_ms"], mbert["macro_f1"], "#1f77b4", "o"),
        ("Encoder-Decoder\n(mT5-small)", eff["encoder_decoder"]["mean_latency_ms"], mt5["macro_f1"], "#2ca02c", "s"),
        ("Decoder-only\n(BLOOMZ-560M)", eff["decoder_only"]["mean_latency_ms"], bloomz["macro_f1"], "#d62728", "^"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    for label, lat, f1, color, marker in points:
        ax.scatter(lat, f1, s=140, color=color, marker=marker, zorder=4, edgecolors="black", linewidths=0.8)
        offset_x = 1.15 if lat < 500 else 0.55
        offset_y = -0.045 if f1 > 0.65 else 0.025
        ax.annotate(
            f"{label}\n(F1={f1:.3f}, {lat:.1f} ms)",
            xy=(lat, f1),
            xytext=(lat * offset_x, f1 + offset_y),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.85),
        )

    # Pareto frontier: mBERT dominates both latency and F1 for NLU
    ax.axhline(mbert["macro_f1"], color="#1f77b4", linestyle="--", alpha=0.35, linewidth=1)
    ax.axvline(eff["encoder_only"]["mean_latency_ms"], color="#1f77b4", linestyle="--", alpha=0.35, linewidth=1)

    ax.set_xscale("log")
    ax.set_xlim(30, 4000)
    ax.set_ylim(0.30, 0.82)
    ax.set_xlabel("Mean Inference Latency (ms/sample, log scale)", fontsize=10)
    ax.set_ylabel("Sentiment Macro-F1 (Test Split)", fontsize=10)
    ax.set_title("Accuracy–Efficiency Trade-off for Amharic Sentiment Analysis (CPU)", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()

    out = out_dir / "Pareto.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_energy(out_dir: Path) -> Path:
    """Plot CodeCarbon energy (uWh) and CO2eq emissions (ug) across architectures."""
    cc = _load("efficiency/codecarbon_comparison.json")
    archs = ["encoder_only", "encoder_decoder", "decoder_only"]
    labels = ["Encoder-only\n(mBERT-Amharic)", "Encoder-Decoder\n(mT5-small)", "Decoder-only\n(BLOOMZ-560M)"]
    energy_uwh = [cc[a]["energy_kwh"] * 1e6 for a in archs]
    co2_ug = [cc[a]["emissions_kg_co2eq"] * 1e9 for a in archs]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.2), dpi=300)

    bars1 = ax1.bar(labels, energy_uwh, color=colors, edgecolor="black", linewidth=0.7, width=0.55)
    ax1.set_ylabel("Energy Consumed (µWh, 30 inferences)", fontsize=9.5)
    ax1.set_title("Energy Footprint (ETH Grid)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + max(energy_uwh) * 0.02, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0, max(energy_uwh) * 1.18)

    bars2 = ax2.bar(labels, co2_ug, color=colors, edgecolor="black", linewidth=0.7, width=0.55)
    ax2.set_ylabel("CO₂eq Emissions (µg CO₂eq, 30 inferences)", fontsize=9.5)
    ax2.set_title("Carbon Emissions (CodeCarbon Offline)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + max(co2_ug) * 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, max(co2_ug) * 1.18)

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelsize=8.5)

    plt.tight_layout()
    out = out_dir / "energy.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_positional(out_dir: Path) -> Path:
    """Plot accuracy across positional perturbations and PF Index."""
    pos = _load("fairness/positional_bias.json")
    variants = ["original", "suffix_neutral", "prefix_neutral", "reversed", "shuffled"]
    vlabels = ["Original", "Suffix\nNeutral", "Prefix\nNeutral", "Reversed", "Shuffled"]

    x = np.arange(len(variants))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=300)
    series = [
        ("encoder_only", f"Encoder-only (mBERT, PF={pos['encoder_only']['pf_index']:.3f})", "#1f77b4"),
        ("encoder_decoder", f"Encoder-Decoder (mT5, PF={pos['encoder_decoder']['pf_index']:.3f})", "#2ca02c"),
        ("decoder_only", f"Decoder-only (BLOOMZ, PF={pos['decoder_only']['pf_index']:.3f})", "#d62728"),
    ]

    for i, (arch, label, color) in enumerate(series):
        vals = [pos[arch]["variant_accuracies"][v] for v in variants]
        ax.bar(x + (i - 1) * width, vals, width, label=label, color=color, edgecolor="black", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(vlabels, fontsize=9)
    ax.set_ylim(0.0, 0.85)
    ax.set_ylabel("Sentiment Accuracy (Test Split)", fontsize=10)
    ax.set_title("Positional Perturbation Sensitivity Across Transformer Paradigms", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()

    out = out_dir / "positional.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def generate_all_figures() -> list[Path]:
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_pareto(fig_dir),
        plot_energy(fig_dir),
        plot_positional(fig_dir),
    ]


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print("Saved:", p)
