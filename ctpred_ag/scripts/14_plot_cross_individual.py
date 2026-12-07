#!/usr/bin/env python3
"""Figures for stage 2: p-value histograms (pooled over cell types) and m1 per cell type."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {"enformer": "Enformer", "ag100kb": "AlphaGenome 100KB"}
COLORS = {"enformer": "#999999", "ag100kb": "#1f77b4"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resdir", default="/storage/work/hvw5476/rotation/ctpred_ag/results/personal")
    p.add_argument("--out", default="/storage/work/hvw5476/rotation/ctpred_ag/figures/stage2_cross_individual.png")
    args = p.parse_args()

    ev = Path(args.resdir) / "eval"
    pg = pd.read_csv(ev / "per_gene.tsv", sep="\t")
    summ = pd.read_csv(ev / "summary.tsv", sep="\t")
    pg = pg[pg["subset"] == "all"]
    runs = [r for r in LABELS if r in pg["run"].unique()]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [1, 1, 2]})
    for ax, run in zip(axes[:2], runs):
        pv = pg.loc[pg["run"] == run, "pearson_p"].dropna()
        ax.hist(pv, bins=20, range=(0, 1), color=COLORS[run], edgecolor="white")
        ax.axhline(len(pv) / 20, color="k", ls="--", lw=1)
        s = summ[(summ.run == run) & (summ.subset == "all") & (summ.stratum == "all_genes") & (summ.celltype == "pooled")].iloc[0]
        ax.set_title(f"{LABELS[run]}\npi1 = {s.pi1:.2f}, p<0.05: {s.n_p05}/{s.n_tested}")
        ax.set_xlabel("Pearson p (gene x cell type)")
        ax.set_ylabel("count")

    s = summ[(summ.subset == "all") & (summ.stratum == "all_genes") & (summ.celltype != "pooled")]
    cts = sorted(s["celltype"].unique())
    x = np.arange(len(cts))
    w = 0.38
    for i, run in enumerate(runs):
        v = s[s.run == run].set_index("celltype").reindex(cts)["m1"]
        axes[2].bar(x + (i - 0.5) * w, v, w, color=COLORS[run], label=LABELS[run])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cts)
    axes[2].set_ylabel("m1 = pi1 x genes")
    axes[2].set_title("Genes with cross-individual signal, per cell type")
    axes[2].legend(frameon=False)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"[DONE] {args.out}")


if __name__ == "__main__":
    main()
