#!/usr/bin/env python3
"""Stage 2 main-result figures (one figure per file): ctPred and l-ctPred, Enformer vs AlphaGenome 100KB."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path("/storage/work/hvw5476/rotation/ctpred_ag")
RUNS = ["enformer", "ag100kb"]
LABELS = {"enformer": "Enformer", "ag100kb": "AlphaGenome 100KB"}
COLORS = {"enformer": "#8c8c8c", "ag100kb": "#1f77b4"}
METHOD_COLORS = {"ctPred": "#1f77b4", "l-ctPred": "#ff7f0e"}
METHOD_DIRS = {"ctPred": "personal_test", "l-ctPred": "personal_test_lctpred"}
CELLTYPES = ["B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"]


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def load(resdir):
    ev = ROOT / "results" / resdir / "eval"
    pg = pd.read_csv(ev / "per_gene.tsv", sep="\t")
    pg = pg[(pg["subset"] == "all") & (~pg["const_pred"].astype(bool))].dropna(subset=["pearson_p"])
    summ = pd.read_csv(ev / "summary.tsv", sep="\t")
    summ = summ[summ["stratum"] == "all_genes"]
    paired = pd.read_csv(ev / "paired.tsv", sep="\t")
    return pg, summ, paired


def new_ax(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def fig_qq(data, methods, title):
    fig, ax = new_ax((5.5, 5))
    styles = {"ctPred": "-", "l-ctPred": "--"}
    n_max = 0
    for method in methods:
        pg = data[method][0]
        for run in RUNS:
            p = np.sort(pg.loc[pg["run"] == run, "pearson_p"].values)
            n = len(p)
            n_max = max(n_max, n)
            exp = -np.log10((np.arange(1, n + 1) - 0.5) / n)
            label = LABELS[run] if len(methods) == 1 else f"{method} {LABELS[run]}"
            ax.plot(exp, -np.log10(p), styles[method], color=COLORS[run], lw=1.6, label=label)
    ranks = np.unique(np.geomspace(1, n_max, 60).astype(int))
    rng = np.random.default_rng(0)
    draws = [rng.beta(i, n_max - i + 1, 2000) for i in ranks]
    lo = -np.log10([np.quantile(d, 0.975) for d in draws])
    hi = -np.log10([np.quantile(d, 0.025) for d in draws])
    xi = -np.log10((ranks - 0.5) / n_max)
    ax.fill_between(xi, lo, hi, color="0.85", zorder=0, label="Null 95% band")
    e = -np.log10(0.5 / n_max)
    ax.plot([0, e], [0, e], color="k", lw=0.8)
    ax.set_xlabel("Expected −log10 p")
    ax.set_ylabel("Observed −log10 p")
    ax.set_title(title)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    return fig


def fig_overall(data):
    fig, ax = new_ax((6.5, 4.8))
    rows = []
    for method, (_, summ, _) in data.items():
        s = summ[(summ["subset"] == "all") & (summ["celltype"] == "pooled")].set_index("run")
        for run in RUNS:
            rows.append((method, run, s.loc[run, "m1"], s.loc[run, "n_p05"], s.loc[run, "n_tested"]))
    df = pd.DataFrame(rows, columns=["method", "run", "m1", "n_p05", "n_tested"])

    x = np.arange(2)
    w = 0.2
    for k, metric in enumerate(["m1", "n_p05"]):
        for j, run in enumerate(RUNS):
            sub = df[df["run"] == run].set_index("method").loc[list(METHOD_DIRS)]
            pos = x + (k * 2 + j - 1.5) * w
            bars = ax.bar(pos, sub[metric], w * 0.95, color=COLORS[run],
                          alpha=1.0 if metric == "m1" else 0.55,
                          hatch=None if metric == "m1" else "//", edgecolor="white")
            for b, v in zip(bars, sub[metric]):
                ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{int(v):,}", ha="center", fontsize=8)
    null = df["n_tested"].mean() * 0.05
    ax.axhline(null, color="k", ls=":", lw=1)
    ax.text(-0.48, null + 20, "5% of tests (null)", fontsize=8, ha="left")
    ax.set_xlim(-0.55, 1.45)
    ax.set_xticks(x)
    ax.set_xticklabels(list(METHOD_DIRS))
    ax.set_ylabel("Count (pooled over 11 cell types)")
    ax.set_ylim(0, 1550)
    ax.legend(handles=[Patch(color=COLORS["enformer"], label="Enformer"),
                       Patch(color=COLORS["ag100kb"], label="AlphaGenome 100KB"),
                       Patch(facecolor="0.4", label="m1 = π1 × tests"),
                       Patch(facecolor="0.4", alpha=0.55, hatch="//", edgecolor="white", label="p < 0.05")],
              fontsize=8, frameon=False, loc="upper center", ncol=2)
    ax.set_title("ctPred vs l-ctPred: overall cross-individual signal")
    return fig


def fig_celltype_delta(data, methods, title):
    fig, ax = new_ax((8, 4.5))
    x = np.arange(len(CELLTYPES))
    w = 0.38 if len(methods) > 1 else 0
    for j, method in enumerate(methods):
        p = data[method][2]
        p = p[p["subset"] == "all"].set_index("celltype").loc[CELLTYPES]
        pos = x + (j - (len(methods) - 1) / 2) * w
        color = METHOD_COLORS[method]
        ax.errorbar(pos, p["delta_m1"], yerr=[p["delta_m1"] - p["delta_m1_lo"], p["delta_m1_hi"] - p["delta_m1"]],
                    fmt="o", color=color, ms=6, capsize=3, lw=1.2, label=method)
        for xi, (_, r) in zip(pos, p.iterrows()):
            s = stars(r["wilcoxon_p"])
            if s:
                ax.text(xi, r["delta_m1_hi"] + 4, s, ha="center", fontsize=11, color=color)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(CELLTYPES)
    ax.set_ylabel("Δm1 (AlphaGenome − Enformer)\nbootstrap 95% CI")
    if len(methods) > 1:
        ax.legend(fontsize=9, frameon=False, loc="lower left")
    ax.set_title(title + "\n(* / ** : Wilcoxon p < 0.05 / 0.01 on paired −log10 p)", fontsize=11)
    return fig


def fig_ancestry(data, method):
    fig, ax = new_ax((6, 4.8))
    paired = data[method][2]
    p = paired[paired["celltype"] == "pooled"].set_index("subset")
    subsets = [("all", "All (258)"), ("European", "European (148)"), ("Asian", "Asian (105)")]
    x = np.arange(len(subsets))
    w = 0.36
    for k, run in enumerate(RUNS):
        vals = [p.loc[s, f"m1_{run}"] for s, _ in subsets]
        bars = ax.bar(x + (k - 0.5) * w, vals, w * 0.95, color=COLORS[run], label=LABELS[run])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 12, f"{int(v):,}", ha="center", fontsize=8)
    for i, (s, _) in enumerate(subsets):
        top = max(p.loc[s, "m1_enformer"], p.loc[s, "m1_ag100kb"])
        ax.text(x[i], top + 70,
                f"Δ = {int(p.loc[s, 'delta_m1']):+d} [{p.loc[s, 'delta_m1_lo']:.0f}, {p.loc[s, 'delta_m1_hi']:.0f}]\n"
                f"Wilcoxon p = {p.loc[s, 'wilcoxon_p']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in subsets])
    ax.set_ylabel("m1 (pooled over 11 cell types)")
    ax.set_ylim(0, 1550)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax.set_title(f"{method}: m1 by ancestry")
    return fig


def fig_scatter(data, method):
    fig, ax = new_ax((5.5, 5.2))
    pg = data[method][0]
    wide = pg.pivot_table(index=["celltype", "gene_name"], columns="run", values="pearson_p").dropna()
    a = -np.log10(wide["enformer"].values)
    b = -np.log10(wide["ag100kb"].values)
    ax.scatter(a, b, s=4, alpha=0.3, color="#1f77b4", lw=0, rasterized=True)
    ax.set_xscale("symlog", linthresh=2)
    ax.set_yscale("symlog", linthresh=2)
    m = max(a.max(), b.max())
    ax.plot([0, m], [0, m], "k", lw=0.8)
    thr = -np.log10(0.05)
    ax.axhline(thr, color="r", ls=":", lw=0.8)
    ax.axvline(thr, color="r", ls=":", lw=0.8)
    only_ag = int(((b > thr) & (a <= thr)).sum())
    only_enf = int(((a > thr) & (b <= thr)).sum())
    both = int(((a > thr) & (b > thr)).sum())
    ax.text(0.03, 0.97, f"p < 0.05 only AlphaGenome: {only_ag}\np < 0.05 only Enformer: {only_enf}\n"
            f"p < 0.05 both: {both}", transform=ax.transAxes, va="top", fontsize=8.5)
    rho = pd.Series(a).corr(pd.Series(b), method="spearman")
    ax.text(0.97, 0.03, f"n = {len(a):,}, Spearman ρ = {rho:.2f}", transform=ax.transAxes, ha="right", fontsize=8.5)
    ax.set_xlabel("Enformer −log10 p (symlog)")
    ax.set_ylabel("AlphaGenome −log10 p (symlog)")
    ax.set_title(f"{method}: paired gene × cell type p-values")
    return fig


def fig_agreement():
    fig, ax = new_ax((5.5, 4.5))
    ag = pd.read_csv(ROOT / "results/personal_test_lctpred/eval/agreement.tsv", sep="\t").dropna()
    bins = np.linspace(0, 1, 51)
    for run in RUNS:
        r = ag.loc[ag["run"] == run, "r_ctpred_lctpred"].clip(lower=0)
        ax.hist(r, bins=bins, color=COLORS[run], histtype="step", lw=1.8,
                label=f"{LABELS[run]} (median {r.median():.3f})")
    ax.set_yscale("log")
    ax.set_xlabel("r(l-ctPred, ctPred) across 258 SLE individuals")
    ax.set_ylabel("Gene × cell type pairs (log scale)")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax.set_title("Linearization fidelity")
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default=str(ROOT / "figures/stage2_main"))
    args = p.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    data = {m: load(d) for m, d in METHOD_DIRS.items()}
    figs = {
        "fig1_qq_ctpred": fig_qq(data, ["ctPred"], "ctPred: QQ plot of cross-individual p-values"),
        "fig2_scatter_ctpred": fig_scatter(data, "ctPred"),
        "fig3_celltype_delta_ctpred": fig_celltype_delta(data, ["ctPred"], "ctPred: Δm1 per cell type"),
        "fig4_ancestry_ctpred": fig_ancestry(data, "ctPred"),
        "fig5_lctpred_agreement": fig_agreement(),
        "fig6_overall_ctpred_vs_lctpred": fig_overall(data),
        "fig7_qq_ctpred_vs_lctpred": fig_qq(data, ["ctPred", "l-ctPred"], "ctPred vs l-ctPred: QQ plot"),
        "fig8_celltype_delta_both": fig_celltype_delta(data, ["ctPred", "l-ctPred"],
                                                       "ctPred vs l-ctPred: Δm1 per cell type"),
        "fig9_ancestry_lctpred": fig_ancestry(data, "l-ctPred"),
    }
    for name, fig in figs.items():
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=200)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    main()
