"""Aggregate looped_paradigms_lab.py results across seeds.

Reads results/paradigms_results.json (seed 0) and results/paradigms_results_seed*.json, prints a markdown table
(mean and min-max across seeds), writes results/seed_summary.json and draws results/paradigms_seeds.png.

Run:  python aggregate_seeds.py
"""
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from looped_paradigms_lab import COLORS, EVAL_GAPS, EVAL_LOOPS, TEXT, TEXT2, TRAIN_GAPS, style_axis

RESULTS_DIR = "results"
NAMES = ["P1", "P2", "P3", "P4a", "P4b"]


def load_runs():
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "paradigms_results*.json")))
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    return paths, runs


def main():
    paths, runs = load_runs()
    print(f"Seeds found: {len(runs)} ({', '.join(os.path.basename(p) for p in paths)})")
    in_rows = [i for i, g in enumerate(EVAL_GAPS) if g <= TRAIN_GAPS[1]]
    ood_rows = [i for i, g in enumerate(EVAL_GAPS) if g > TRAIN_GAPS[1]]
    k3, k16 = EVAL_LOOPS.index(3), EVAL_LOOPS.index(16)

    summary = {}
    for name in NAMES:
        accs = np.stack([np.array(r[name]["acc"]) for r in runs])  # [seeds, gaps, loops]
        in_curve = accs[:, in_rows].mean(1)  # [seeds, loops]
        ood_curve = accs[:, ood_rows].mean(1)
        summary[name] = {
            "label": runs[0][name]["label"],
            "in_K3": in_curve[:, k3].tolist(),
            "in_K16": in_curve[:, k16].tolist(),
            "ood_best": ood_curve.max(1).tolist(),
            "ood_best_K": [EVAL_LOOPS[int(i)] for i in ood_curve.argmax(1)],
            "ood_curve_mean": ood_curve.mean(0).tolist(),
            "ood_curve_min": ood_curve.min(0).tolist(),
            "ood_curve_max": ood_curve.max(0).tolist(),
            "in_curve_mean": in_curve.mean(0).tolist(),
            "conv_K16": [r[name]["conv"][-1] for r in runs],
            "compute_M": runs[0][name]["core_apps"] / 1e6,
        }
    summary["P4b_solve_acc_by_gap"] = {
        "gaps": runs[0]["P4b_deq"]["gaps"],
        "acc": [r["P4b_deq"]["acc"] for r in runs],
        "iters": [r["P4b_deq"]["iters"] for r in runs],
    }
    summary["P4a_far_exit_by_gap"] = {
        "gaps": runs[0]["P4a_exit"]["gaps"],
        "far_exit": [r["P4a_exit"]["far_exit"] for r in runs],
    }

    fmt = lambda xs: f"{np.mean(xs) * 100:5.1f} ({np.min(xs) * 100:.0f}-{np.max(xs) * 100:.0f})"
    print(f"\n| Variant | In-dist, K=3 | In-dist, K=16 | Best OOD (K) | State change at loop 16 | Compute |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name in NAMES:
        s = summary[name]
        ks = "/".join(str(k) for k in s["ood_best_K"])
        print(f"| {s['label']} | {fmt(s['in_K3'])} | {fmt(s['in_K16'])} | {fmt(s['ood_best'])} (K={ks}) | "
              f"{np.median(s['conv_K16']):.1e} | {s['compute_M']:.1f}M |")
    p4b = summary["P4b_solve_acc_by_gap"]
    print("\nP4b solve-to-tolerance accuracy by gap (mean over seeds):",
          dict(zip(p4b["gaps"], np.round(np.mean(p4b["acc"], 0) * 100, 1).tolist())))
    print("P4b iterations by gap (mean):", dict(zip(p4b["gaps"], np.round(np.mean(p4b["iters"], 0), 1).tolist())))
    p4a = summary["P4a_far_exit_by_gap"]
    print("P4a farthest-cell exit loop by gap (mean):",
          dict(zip(p4a["gaps"], np.round(np.mean(p4a["far_exit"], 0), 2).tolist())))

    with open(os.path.join(RESULTS_DIR, "seed_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name in NAMES:
        s = summary[name]
        ax.fill_between(EVAL_LOOPS, s["ood_curve_min"], s["ood_curve_max"], color=COLORS[name], alpha=0.15, linewidth=0)
        ax.plot(EVAL_LOOPS, s["ood_curve_mean"], color=COLORS[name], linewidth=2, marker="o", markersize=4,
                label=s["label"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(EVAL_LOOPS, EVAL_LOOPS)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Test-time loops K", fontsize=9, color=TEXT2)
    ax.set_ylabel("Exact-sequence accuracy, OOD gaps 10-24", fontsize=9, color=TEXT2)
    ax.set_title(f"Only random-depth pretraining turns extra loops into OOD reach (mean, band = min-max of {len(runs)} seeds)",
                 fontsize=10, color=TEXT, loc="left")
    style_axis(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "paradigms_seeds.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"\nSaved {out} and {os.path.join(RESULTS_DIR, 'seed_summary.json')}")


if __name__ == "__main__":
    main()
