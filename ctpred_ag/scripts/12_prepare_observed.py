#!/usr/bin/env python3
"""Observed per-individual expression for the stage-2 cross-individual test.

For each cell type: genotyped individuals only; genes of the stage-2 list
expressed (TPM > 0) in at least --min_frac of individuals; log1p(TPM), rank
inverse-normal transform per gene, then residualize on disease status, sex,
age and the first 5 genotype PCs (as in the eQTLs_dis_cov analysis, plus
ancestry PCs).

Outputs under <outdir>/:
  covariates.tsv
  observed_<celltype>.tsv   genes x individuals (residualized INT expression)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

TPM_DIR = "/storage/group/dxl46/default/private/datasets_refs/sle_eqtls/tpm_processed"
DBGAP = "/storage/group/dxl46/default/private/datasets_refs/GSE174188_scRNASeq_SLE"
SUBJECT = f"{DBGAP}/phs002812.v1.pht011923.v1.p1.SLE_MuxSeq_Subject.MULTI.txt.gz"
PHENO = f"{DBGAP}/phs002812.v1.pht011925.v1.p1.c1.SLE_MuxSeq_Subject_Phenotypes.GRU.txt.gz"
PCS = f"{DBGAP}/plink/pca/filtered_dbgap_merged_PCA.eigenvec"
CELLTYPES = ["B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"]


def read_dbgap(path):
    return pd.read_csv(path, sep="\t", comment="#", dtype=str, index_col=False).dropna(how="all", axis=1)


def int_transform(x):
    return norm.ppf((rankdata(x) - 0.5) / len(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genes", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv")
    p.add_argument("--samples", default="/storage/work/hvw5476/rotation/ctpred_ag/genotype/sample_batches.tsv")
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/results/personal/observed")
    p.add_argument("--min_frac", type=float, default=0.2)
    p.add_argument("--n_pcs", type=int, default=5)
    args = p.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    genes = pd.read_csv(args.genes, sep="\t")["gene_name"].tolist()
    genotyped = set(pd.read_csv(args.samples, sep="\t")["IID"])

    subj = read_dbgap(SUBJECT).set_index("SUBJECT_ID")
    ph = read_dbgap(PHENO).set_index("SUBJECT_ID")
    pcs = pd.read_csv(PCS, sep=r"\s+").set_index("IID")
    cov = pd.DataFrame({
        "sle": (ph["AFFECTION_STATUS"].astype(int) == 2).astype(float),
        "female": (subj["SEX"].reindex(ph.index).astype(float) == 2).astype(float),
        "age": ph["AGE"].astype(float),
        "race": ph["RACE"],
    })
    for k in range(1, args.n_pcs + 1):
        cov[f"PC{k}"] = pcs[f"PC{k}"].reindex(cov.index)
    cov = cov[cov.index.isin(genotyped)].dropna()
    cov.index.name = "IID"
    cov.to_csv(out / "covariates.tsv", sep="\t")
    print(f"[INFO] covariates for {len(cov)} genotyped individuals; race {cov['race'].value_counts().to_dict()}")

    rows = []
    for ct in CELLTYPES:
        tpm = pd.read_csv(f"{TPM_DIR}/{ct}_tpm.txt").drop_duplicates("gene_name").set_index("gene_name")
        ids = [c for c in tpm.columns[6:] if c in cov.index]
        x = tpm.loc[tpm.index.isin(genes), ids].astype(float)
        x = x[(x > 0).mean(axis=1) >= args.min_frac]
        y = np.log1p(x.to_numpy())
        y = np.apply_along_axis(int_transform, 1, y)
        C = cov.loc[ids].drop(columns="race")
        C = np.column_stack([np.ones(len(C)), C.to_numpy(float)])
        beta, *_ = np.linalg.lstsq(C, y.T, rcond=None)
        resid = y - (C @ beta).T
        pd.DataFrame(resid, index=x.index, columns=ids).to_csv(out / f"observed_{ct}.tsv", sep="\t",
                                                                 float_format="%.5f")
        rows.append({"celltype": ct, "n_individuals": len(ids), "n_genes": len(x)})
        print(f"[INFO] {ct}: {len(ids)} individuals, {len(x)}/{len(genes)} genes expressed", flush=True)
    pd.DataFrame(rows).to_csv(out / "observed_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
