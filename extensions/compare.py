"""
Generate comparison charts for all JEPA variants.

Modes:
  --mode vg   : baseline vs VG-Euclidean (Phase 3 results)
  --mode dm   : baseline vs Density Matrix (Phase 4 results)
  --mode full : all three variants on one chart

Usage:
  python extensions/compare.py --mode full --output results/comparison_full.png
"""

import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def wilson_ci(successes, n, z=1.96):
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - margin, center + margin


def plot_variants(variant_map: dict, output_path: str, title: str):
    """
    variant_map: {label: (results_dict, key_normal, key_occluded)}
    """
    conditions = ["Normal", "Occluded (noise σ=5)"]
    n_variants = len(variant_map)
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(max(8, 3 * n_variants), 5))
    x = np.arange(len(conditions))
    total_width = 0.7
    width = total_width / n_variants
    offsets = np.linspace(-total_width / 2 + width / 2, total_width / 2 - width / 2, n_variants)

    for i, (label, (results, key_normal, key_occ)) in enumerate(variant_map.items()):
        rates, errs_lo, errs_hi = [], [], []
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
            x + offsets[i], rates, width,
            label=label, color=palette[i],
            yerr=[errs_lo, errs_hi], capsize=4,
            error_kw={"elinewidth": 1.5, "ecolor": "black", "alpha": 0.7},
            alpha=0.88,
        )
        for bar, rate, key in zip(bars, rates, (key_normal, key_occ)):
            n_envs = results[key]["n_envs"]
            s = int(round(rate * n_envs))
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{rate:.2f}\n({s}/{n_envs})",
                ha="center", va="bottom", fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=11)
    ax.set_ylabel("Success Rate", fontsize=12)
    ax.set_ylim(0, 0.55)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = "Error bars: 95% Wilson CI  |  Occlusion: Gaussian noise σ=5 on goal latent  |  All models: 5-epoch training, Mac MPS"
    fig.text(0.5, -0.02, note, ha="center", fontsize=7.5, color="gray")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")


def print_table(rows: list):
    print("\nFull Results Table (n=40 each)")
    print("-" * 55)
    print(f"{'Condition':<35} {'Success Rate':>12} {'Raw':>6}")
    print("-" * 55)
    for label, sr, s, n in rows:
        print(f"{label:<35} {sr:>12.3f} {s:>3}/{n}")
    print("-" * 55)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vg_results", default="results/occlusion_results.json")
    p.add_argument("--dm_results", default="results/occlusion_dm_results.json")
    p.add_argument("--mode", choices=["vg", "dm", "full"], default="full")
    p.add_argument("--output", default="results/comparison_full.png")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    vg_res = load_results(args.vg_results)
    dm_res = load_results(args.dm_results)

    # Use Phase 3 baseline (larger n, more reliable occluded result)
    baseline = vg_res

    if args.mode == "vg":
        variant_map = {
            "Baseline PLDM": (baseline, "baseline_normal", "baseline_occluded"),
            "VG-Euclidean (ours)": (vg_res, "vg_normal", "vg_occluded"),
        }
        title = "Baseline vs Value-Guided JEPA\nunder Normal and Occluded Goal Conditions"
        plot_variants(variant_map, args.output, title)

    elif args.mode == "dm":
        variant_map = {
            "Baseline PLDM": (dm_res, "baseline_normal", "baseline_occluded"),
            "DM-JEPA (ours)": (dm_res, "dm_normal", "dm_occluded"),
        }
        title = "Baseline vs Density Matrix JEPA\nunder Normal and Occluded Goal Conditions"
        plot_variants(variant_map, args.output, title)

    else:  # full
        variant_map = {
            "Baseline PLDM": (baseline, "baseline_normal", "baseline_occluded"),
            "VG-Euclidean": (vg_res, "vg_normal", "vg_occluded"),
            "DM-JEPA": (dm_res, "dm_normal", "dm_occluded"),
        }
        title = "All JEPA Variants: Normal vs Occluded Goal Conditions\n(Baseline, Value-Guided, Density Matrix)"
        plot_variants(variant_map, args.output, title)

        rows = [
            ("Baseline — Normal",      baseline["baseline_normal"]["success_rate"],  14, 40),
            ("Baseline — Occluded",    baseline["baseline_occluded"]["success_rate"], 7, 40),
            ("VG-Euclidean — Normal",  vg_res["vg_normal"]["success_rate"],           3, 40),
            ("VG-Euclidean — Occluded",vg_res["vg_occluded"]["success_rate"],         1, 40),
            ("DM-JEPA — Normal",       dm_res["dm_normal"]["success_rate"],           1, 40),
            ("DM-JEPA — Occluded",     dm_res["dm_occluded"]["success_rate"],         0, 40),
        ]
        print_table(rows)

    # Also save a legacy vg-only chart for backwards compat
    if args.mode == "full":
        vg_only = {
            "Baseline PLDM": (baseline, "baseline_normal", "baseline_occluded"),
            "VG-Euclidean (ours)": (vg_res, "vg_normal", "vg_occluded"),
        }
        plot_variants(vg_only, "results/comparison.png",
                      "Baseline vs Value-Guided JEPA\nunder Normal and Occluded Goal Conditions")
