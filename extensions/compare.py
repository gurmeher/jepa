"""
Generate bar chart comparing baseline vs VG-Euclidean across normal/occluded conditions.

Usage:
  python extensions/compare.py --results results/occlusion_results.json --output results/comparison.png
"""

import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def wilson_ci(successes, n, z=1.96):
    """Wilson score interval for a proportion."""
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - margin, center + margin


def plot_comparison(results: dict, output_path: str):
    conditions = ["Normal", "Occluded (noise σ=5)"]
    variants = {
        "Baseline PLDM": ("baseline_normal", "baseline_occluded"),
        "VG-Euclidean (ours)": ("vg_normal", "vg_occluded"),
    }

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(conditions))
    width = 0.35
    colors = {"Baseline PLDM": "#4C72B0", "VG-Euclidean (ours)": "#DD8452"}
    offsets = [-width / 2, width / 2]

    for i, (label, (key_normal, key_occ)) in enumerate(variants.items()):
        rates = []
        errs_lo = []
        errs_hi = []
        for key in (key_normal, key_occ):
            d = results[key]
            sr = d["success_rate"]
            n = d["n_envs"]
            s = int(round(sr * n))
            lo, hi = wilson_ci(s, n)
            rates.append(sr)
            errs_lo.append(sr - lo)
            errs_hi.append(hi - sr)

        bars = ax.bar(
            x + offsets[i],
            rates,
            width,
            label=label,
            color=colors[label],
            yerr=[errs_lo, errs_hi],
            capsize=5,
            error_kw={"elinewidth": 1.5, "ecolor": "black", "alpha": 0.7},
            alpha=0.88,
        )

        for bar, rate, n_envs in zip(
            bars,
            rates,
            [results[k]["n_envs"] for k in (key_normal, key_occ)],
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{rate:.2f}\n(n={n_envs})",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=11)
    ax.set_ylabel("Success Rate", fontsize=12)
    ax.set_ylim(0, 0.55)
    ax.set_title(
        "Baseline vs Value-Guided JEPA\nunder Normal and Occluded Goal Conditions",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=10)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = (
        "Error bars: 95% Wilson CI  |  "
        "Occlusion: Gaussian noise (σ=5) added to goal latent  |  "
        "Both models: 5-epoch training, Mac MPS"
    )
    fig.text(0.5, -0.02, note, ha="center", fontsize=7.5, color="gray")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")

    # Also print text table
    print("\n4-Condition Comparison (n=40 each)")
    print("-" * 50)
    print(f"{'Condition':<30} {'Success Rate':>12} {'Raw':>8}")
    print("-" * 50)
    for key, label in [
        ("baseline_normal", "Baseline — Normal"),
        ("baseline_occluded", "Baseline — Occluded"),
        ("vg_normal", "VG-Euclidean — Normal"),
        ("vg_occluded", "VG-Euclidean — Occluded"),
    ]:
        d = results[key]
        s = int(round(d["success_rate"] * d["n_envs"]))
        print(f"{label:<30} {d['success_rate']:>12.3f} {s:>4}/{d['n_envs']}")
    print("-" * 50)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/occlusion_results.json")
    p.add_argument("--output", default="results/comparison.png")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = load_results(args.results)
    plot_comparison(results, args.output)
