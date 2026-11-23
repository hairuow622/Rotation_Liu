#!/usr/bin/env python3
"""Plot test Spearman for Enformer, AlphaGenome 100KB and AlphaGenome 1MB."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="/storage/work/hvw5476/rotation/ctpred_ag/results")
    p.add_argument("--out", default="/storage/work/hvw5476/rotation/ctpred_ag/figures/three_groups_spearman.png")
    args = p.parse_args()

    res = Path(args.results_dir)
    model = pd.read_csv(res / "comparison_enformer_vs_ag100kb.tsv", sep="\t").set_index("celltype")
    window = pd.read_csv(res / "comparison_ag100kb_vs_ag1mb.tsv", sep="\t").set_index("celltype")
    cts = list(model.index)

    scores = {"Enformer": model["A_spearman"],
              "AlphaGenome 100KB": model["B_spearman"],
              "AlphaGenome 1MB": window.loc[cts, "B_spearman"]}
    colors = ["#7f7f7f", "#6baed6", "#08519c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(cts))
    w = 0.27
    for k, (name, s) in enumerate(scores.items()):
        ax1.bar(x + (k - 1) * w, s.loc[cts], w, label=name, color=colors[k])
    ax1.set_xticks(x)
    ax1.set_xticklabels(cts)
    ax1.set_ylim(0.72, 0.83)
    ax1.set_ylabel("Test Spearman")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)

    y = np.arange(len(cts))
    for off, df, name, c in [(-0.17, model, "Model: AG 100KB - Enformer", colors[1]),
                             (0.17, window.loc[cts], "Window: AG 1MB - AG 100KB", colors[2])]:
        d = df["diff_spearman"].to_numpy()
        err = [d - df["diff_spearman_ci_low"].to_numpy(), df["diff_spearman_ci_high"].to_numpy() - d]
        ax2.errorbar(d, y + off, xerr=err, fmt="o", color=c, capsize=3, label=name)
    ax2.axvline(0, color="k", lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cts)
    ax2.invert_yaxis()
    ax2.set_xlabel("Spearman difference (95% CI)")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"[DONE] {args.out}")


if __name__ == "__main__":
    main()
