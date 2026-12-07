#!/usr/bin/env python3
"""Compare ctPred and l-ctPred on the SLE cross-individual test.

Reads the eval summaries written by 13_eval_cross_individual.py for ctPred
(results/personal_test) and l-ctPred (results/personal_test_lctpred), and
measures how closely l-ctPred reproduces ctPred in the SLE individuals
(per gene x cell type Pearson r across individuals).

Outputs under <lctpred resdir>/eval/:
  compare_summary.tsv    pi1 / m1 / n_p05 for {ctPred, l-ctPred} x {enformer, ag100kb}
  agreement.tsv          per gene x cell type r(ctPred, l-ctPred) for each model
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/storage/work/hvw5476/rotation/ctpred_ag")
CELLTYPES = ["B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"]
RUNS = ["enformer", "ag100kb"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ctpred", default=str(ROOT / "results/personal_test"))
    p.add_argument("--lctpred", default=str(ROOT / "results/personal_test_lctpred"))
    args = p.parse_args()
    a, b = Path(args.ctpred), Path(args.lctpred)

    s = []
    for name, d in [("ctPred", a), ("l-ctPred", b)]:
        x = pd.read_csv(d / "eval/summary.tsv", sep="\t")
        x = x[(x.stratum == "all_genes")]
        x.insert(0, "method", name)
        s.append(x)
    s = pd.concat(s)
    s.to_csv(b / "eval/compare_summary.tsv", sep="\t", index=False, float_format="%.4f")
    show = s[(s.subset == "all") & (s.celltype == "pooled")][["method", "run", "n_tested", "pi1", "m1", "n_p05"]]
    print(show.to_string(index=False))

    rows = []
    for run in RUNS:
        for ct in CELLTYPES:
            c = pd.read_csv(a / run / f"pred_{ct}.tsv", sep="\t", index_col=0)
            l = pd.read_csv(b / run / f"pred_{ct}.tsv", sep="\t", index_col=0)
            genes = c.index.intersection(l.index)
            for g in genes:
                x, y = c.loc[g, l.columns].to_numpy(float), l.loc[g].to_numpy(float)
                r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
                rows.append({"run": run, "celltype": ct, "gene_name": g, "r_ctpred_lctpred": r})
    ag = pd.DataFrame(rows)
    ag.to_csv(b / "eval/agreement.tsv", sep="\t", index=False, float_format="%.4f")
    print(ag.groupby("run")["r_ctpred_lctpred"].describe().round(3).to_string())


if __name__ == "__main__":
    main()
