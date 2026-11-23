#!/usr/bin/env python3
"""Compare two ctPred runs on identical test genes with a paired gene bootstrap."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="/storage/work/hvw5476/rotation/ctpred_ag/results")
    p.add_argument("--run_a", default="enformer")
    p.add_argument("--run_b", default="alphagenome")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--out", default="/storage/work/hvw5476/rotation/ctpred_ag/results/comparison_A_vs_B.tsv")
    args = p.parse_args()

    res = Path(args.results_dir)
    sa = pd.read_csv(res / args.run_a / "summary.tsv", sep="\t").set_index("celltype")
    sb = pd.read_csv(res / args.run_b / "summary.tsv", sep="\t").set_index("celltype")
    rng = np.random.default_rng(0)
    rows = []
    for ct in sa.index.intersection(sb.index):
        a = pd.read_csv(res / args.run_a / f"test_pred_{ct}.tsv", sep="\t").set_index("gene_name")
        b = pd.read_csv(res / args.run_b / f"test_pred_{ct}.tsv", sep="\t").set_index("gene_name")
        genes = a.index.intersection(b.index)
        y = a.loc[genes, "observed"].to_numpy()
        pa = a.loc[genes, "predicted"].to_numpy()
        pb = b.loc[genes, "predicted"].to_numpy()
        n = len(genes)
        boot = {"pearson": [], "spearman": []}
        for _ in range(args.n_boot):
            i = rng.integers(0, n, n)
            boot["pearson"].append(pearsonr(y[i], pb[i])[0] - pearsonr(y[i], pa[i])[0])
            boot["spearman"].append(spearmanr(y[i], pb[i])[0] - spearmanr(y[i], pa[i])[0])
        row = {"celltype": ct, "n_test_genes": n,
               "A_best_preprocess": sa.loc[ct, "best_preprocess"],
               "B_best_preprocess": sb.loc[ct, "best_preprocess"]}
        for m, f in [("pearson", pearsonr), ("spearman", spearmanr)]:
            ra, rb = f(y, pa)[0], f(y, pb)[0]
            lo, hi = np.percentile(boot[m], [2.5, 97.5])
            row.update({f"A_{m}": ra, f"B_{m}": rb, f"diff_{m}": rb - ra,
                        f"diff_{m}_ci_low": lo, f"diff_{m}_ci_high": hi})
        row.update({"A_original_cfg_pearson": sa.loc[ct, "original_config_test_pearson"],
                    "B_original_cfg_pearson": sb.loc[ct, "original_config_test_pearson"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False)
    cols = ["celltype", "n_test_genes", "A_spearman", "B_spearman", "diff_spearman",
            "diff_spearman_ci_low", "diff_spearman_ci_high"]
    print(out[cols].round(3).to_string(index=False))
    print(f"mean diff spearman {out['diff_spearman'].mean():.3f}")
    print(f"[DONE] {args.out}")


if __name__ == "__main__":
    main()
