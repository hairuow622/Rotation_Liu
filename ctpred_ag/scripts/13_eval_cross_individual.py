#!/usr/bin/env python3
"""Cross-individual evaluation of personal ctPred predictions (stage 2).

Per cell type and gene: Pearson r / p and Spearman rho / p between predicted
and observed (residualized) expression across individuals. As in scPrediXcan,
the primary metric ignores the sign: pi1 = 1 - pi0 (Storey, lambda = 0.5) on
the Pearson p-values and m1 = pi1 x number of genes.

Paired comparison of the two runs on the same genes: Wilcoxon signed-rank on
-log10 p, and 1,000 gene bootstraps for the differences in m1 and in the
number of genes with p < 0.05.

Outputs under <resdir>/eval/:
  per_gene.tsv   every run x subset x cell type x gene
  summary.tsv    run x subset x cell type (and pooled) summaries
  paired.tsv     run_b - run_a differences with 95% bootstrap CI
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

CELLTYPES = ["B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"]
EQTL_CT = {"T4": "CD4", "T8": "CD8"}
Z_EGENE = 4.42


def pi1(p, lam=0.5):
    p = np.asarray(p)
    p = p[np.isfinite(p)]
    if len(p) == 0:
        return np.nan
    pi0 = min(1.0, np.mean(p > lam) / (1 - lam))
    return 1 - pi0


def per_gene(pred, obs, ids):
    rows = []
    for g in pred.index.intersection(obs.index):
        x = pred.loc[g, ids].to_numpy(float)
        y = obs.loc[g, ids].to_numpy(float)
        if np.ptp(x) == 0:
            rows.append({"gene_name": g, "n": len(ids), "const_pred": True})
            continue
        r, p = pearsonr(x, y)
        rho, ps = spearmanr(x, y)
        rows.append({"gene_name": g, "n": len(ids), "const_pred": False, "pearson_r": r, "pearson_p": p,
                     "spearman_rho": rho, "spearman_p": ps, "pred_sd": x.std()})
    return pd.DataFrame(rows)


def summarize(d):
    p = d["pearson_p"].dropna()
    return {"n_genes": len(d), "n_const_pred": int(d["const_pred"].sum()), "n_tested": len(p),
            "pi1": pi1(p), "m1": pi1(p) * len(p), "n_p05": int((p < 0.05).sum()),
            "median_abs_r": float(d["pearson_r"].abs().median()), "frac_r_pos": float((d["pearson_r"] > 0).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resdir", default="/storage/work/hvw5476/rotation/ctpred_ag/results/personal")
    p.add_argument("--run_a", default="enformer")
    p.add_argument("--run_b", default="ag100kb")
    p.add_argument("--genes", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv")
    p.add_argument("--n_boot", type=int, default=1000)
    args = p.parse_args()

    res = Path(args.resdir)
    (res / "eval").mkdir(exist_ok=True)
    cov = pd.read_csv(res / "observed" / "covariates.tsv", sep="\t", index_col=0)
    ginfo = pd.read_csv(args.genes, sep="\t").set_index("gene_name")
    subsets = {"all": cov.index, "European": cov.index[cov["race"] == "European"],
               "Asian": cov.index[cov["race"] == "Asian"]}

    allrows = []
    for ct in CELLTYPES:
        obs = pd.read_csv(res / "observed" / f"observed_{ct}.tsv", sep="\t", index_col=0)
        preds = {r: pd.read_csv(res / r / f"pred_{ct}.tsv", sep="\t", index_col=0) for r in (args.run_a, args.run_b)}
        genes = obs.index.intersection(preds[args.run_a].index).intersection(preds[args.run_b].index)
        for sub, sids in subsets.items():
            ids = [i for i in obs.columns if i in set(sids) and i in preds[args.run_a].columns]
            for run, pr in preds.items():
                d = per_gene(pr.loc[genes], obs.loc[genes], ids)
                d.insert(0, "celltype", ct)
                d.insert(0, "subset", sub)
                d.insert(0, "run", run)
                allrows.append(d)
    pg = pd.concat(allrows, ignore_index=True)
    eq_col = pg["celltype"].map(lambda c: f"maxz_{EQTL_CT.get(c, c)}")
    pg["batch"] = pg["gene_name"].map(ginfo["batch"])
    pg["eqtl_in_celltype"] = [bool(ginfo.at[g, c] > Z_EGENE) if c in ginfo.columns and pd.notna(ginfo.at[g, c])
                              else False for g, c in zip(pg["gene_name"], eq_col)]
    pg.to_csv(res / "eval" / "per_gene.tsv", sep="\t", index=False, float_format="%.6g")

    srows = []
    strata = {"all_genes": lambda d: d, "batch1": lambda d: d[d["batch"] == 1], "batch2": lambda d: d[d["batch"] == 2],
              "eqtl_in_ct": lambda d: d[d["eqtl_in_celltype"]], "no_eqtl_in_ct": lambda d: d[~d["eqtl_in_celltype"]]}
    for (run, sub), d in pg.groupby(["run", "subset"]):
        for sname, f in strata.items():
            dd = f(d)
            for ct, dct in list(dd.groupby("celltype")) + [("pooled", dd)]:
                srows.append({"run": run, "subset": sub, "stratum": sname, "celltype": ct, **summarize(dct)})
    summ = pd.DataFrame(srows)
    summ.to_csv(res / "eval" / "summary.tsv", sep="\t", index=False, float_format="%.4f")

    rng = np.random.default_rng(1)
    prow = []
    for sub in subsets:
        for ct in CELLTYPES + ["pooled"]:
            sel = (pg["subset"] == sub) & ((pg["celltype"] == ct) if ct != "pooled" else True)
            a = pg[sel & (pg["run"] == args.run_a)].set_index(["celltype", "gene_name"])
            b = pg[sel & (pg["run"] == args.run_b)].set_index(["celltype", "gene_name"])
            k = a.index.intersection(b.index)
            pa, pb = a.loc[k, "pearson_p"].to_numpy(), b.loc[k, "pearson_p"].to_numpy()
            ok = np.isfinite(pa) & np.isfinite(pb)
            pa, pb = pa[ok], pb[ok]
            if len(pa) < 5:
                continue
            la, lb = -np.log10(pa), -np.log10(pb)
            boot_m1, boot_n = [], []
            for _ in range(args.n_boot):
                i = rng.integers(0, len(pa), len(pa))
                boot_m1.append(pi1(pb[i]) * len(i) - pi1(pa[i]) * len(i))
                boot_n.append(int((pb[i] < 0.05).sum()) - int((pa[i] < 0.05).sum()))
            ra, rb = a.loc[k, "pearson_r"].to_numpy()[ok], b.loc[k, "pearson_r"].to_numpy()[ok]
            prow.append({"subset": sub, "celltype": ct, "n_pairs": len(pa),
                         f"m1_{args.run_a}": pi1(pa) * len(pa), f"m1_{args.run_b}": pi1(pb) * len(pb),
                         "delta_m1": pi1(pb) * len(pb) - pi1(pa) * len(pa),
                         "delta_m1_lo": np.percentile(boot_m1, 2.5), "delta_m1_hi": np.percentile(boot_m1, 97.5),
                         f"n_p05_{args.run_a}": int((pa < 0.05).sum()), f"n_p05_{args.run_b}": int((pb < 0.05).sum()),
                         "delta_n_p05_lo": np.percentile(boot_n, 2.5), "delta_n_p05_hi": np.percentile(boot_n, 97.5),
                         "median_delta_neglog10p": float(np.median(lb - la)),
                         "wilcoxon_p": float(wilcoxon(lb, la).pvalue) if np.any(lb != la) else np.nan,
                         "sign_concordance": float(np.mean(np.sign(ra) == np.sign(rb)))})
    paired = pd.DataFrame(prow)
    paired.to_csv(res / "eval" / "paired.tsv", sep="\t", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(paired[paired["subset"] == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
