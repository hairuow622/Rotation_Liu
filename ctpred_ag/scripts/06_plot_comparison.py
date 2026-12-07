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
    ag100 = pd.read_csv(res / "comparison_enformer_vs_ag100kb.tsv", sep="\t").set_index("celltype")
    ag1m = pd.read_csv(res / "comparison_A_vs_B.tsv", sep="\t").set_index("celltype")
    cts = list(ag100.index)
    ag1m = ag1m.loc[cts]

    scores = {"Enformer": ag100["A_spearman"],
              "AlphaGenome 100KB": ag100["B_spearman"],
              "AlphaGenome 1MB": ag1m["B_spearman"]}
    colors = ["#7f7f7f", "#6baed6", "#08519c"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.6, 1, 1]})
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
    xmax = max(ag100["diff_spearman_ci_high"].max(), ag1m["diff_spearman_ci_high"].max()) * 1.08
    for ax, df, title, c in [(ax2, ag100, "AG 100KB - Enformer", colors[1]),
                             (ax3, ag1m, "AG 1MB - Enformer", colors[2])]:
        d = df["diff_spearman"].to_numpy()
        err = [d - df["diff_spearman_ci_low"].to_numpy(), df["diff_spearman_ci_high"].to_numpy() - d]
        ax.errorbar(d, y, xerr=err, fmt="o", color=c, capsize=3)
        ax.set_xlim(-0.003, xmax)
        ax.set_yticks(y)
        ax.set_yticklabels(cts)
        ax.invert_yaxis()
        ax.set_title(f"{title} (mean {d.mean():+.3f})")
        ax.set_xlabel("Spearman difference (95% CI)")

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"[DONE] {args.out}")


if __name__ == "__main__":
    main()
