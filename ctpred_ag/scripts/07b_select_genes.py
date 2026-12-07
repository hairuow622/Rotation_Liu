#!/usr/bin/env python3
"""Select the stage-2 gene subset: known eGenes on the test chromosomes.

A gene is kept if it is in the stage-1 shared gene list, lies on a test
chromosome (chr5, 12, 20), and its strongest Perez cis-eQTL in any cell type
reaches p < 1e-5 (|z| > 4.42, z = beta / se). Genes are ordered by priority:
batch 1 (p < 5e-8, |z| > 5.45) first, then batch 2, strongest first within
each batch.

Output: gene_lists/stage2_egenes104.tsv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EQTL_DIR = "/storage/group/dxl46/default/private/datasets_refs/sle_eqtls/eQTLs"
TEST_CHROMS = [5, 12, 20]
Z_EGENE = 4.42   # two-sided p = 1e-5
Z_BATCH1 = 5.45  # two-sided p = 5e-8


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tss", default="/storage/work/hvw5476/rotation/data/scprediXcan_ref/coding_gene_biomart_TSS_dictionary.csv")
    p.add_argument("--gene_list", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/genes_shared_final.txt")
    p.add_argument("--out", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv")
    args = p.parse_args()

    shared = {g.strip() for g in open(args.gene_list) if g.strip()}
    zmax = {}
    for f in sorted(Path(EQTL_DIR).glob("*_ALL_cis_eQTLs.txt")):
        ct = f.name.split("_ALL")[0]
        d = pd.read_csv(f, sep="\t", usecols=["gene", "chr", "beta.est", "beta.se"])
        d = d[d["chr"].isin(TEST_CHROMS)]
        d["absz"] = (d["beta.est"] / d["beta.se"]).abs()
        zmax[ct] = d.groupby("gene")["absz"].max()
        print(f"[INFO] {ct}: {zmax[ct].size} genes tested on test chromosomes")
    z = pd.DataFrame(zmax)
    z.columns = [f"maxz_{c}" for c in z.columns]
    z = z[z.index.isin(shared)]
    z["maxz_any"] = z.max(axis=1)
    z["best_celltype"] = z.drop(columns="maxz_any").idxmax(axis=1).str.replace("maxz_", "")
    z = z[z["maxz_any"] > Z_EGENE].copy()
    z["batch"] = np.where(z["maxz_any"] > Z_BATCH1, 1, 2)

    tss = pd.read_csv(args.tss, index_col=0)
    tss = tss.dropna(subset=["external_gene_name"]).drop_duplicates("external_gene_name")
    tss["chrom"] = tss["TSS_enformer_input"].str.split("_").str[0]
    tss = tss.set_index("external_gene_name")[["ensembl_gene_id", "chrom", "transcription_start_site"]]
    out = tss.join(z, how="inner").rename(columns={"transcription_start_site": "tss"})
    out.index.name = "gene_name"
    out = out.sort_values(["batch", "maxz_any"], ascending=[True, False]).reset_index()
    out.insert(1, "priority", np.arange(1, len(out) + 1))
    out.to_csv(args.out, sep="\t", index=False, float_format="%.3f")
    print(f"[DONE] {args.out}: {len(out)} genes; batch sizes {out['batch'].value_counts().sort_index().to_dict()}; "
          f"chroms {out['chrom'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
