#!/usr/bin/env python3
"""Build ctPred training targets from SLE pseudobulk TPM.

Follows scPrediXcan data_prep.py: restrict to genes in the reference gene
list, fill genes absent from the single-cell data with 0, average across
individuals, then convert to rank-based percentiles.

Output: <outdir>/<celltype>.csv with columns gene_name, chromo, mean_expression
"""

import argparse
from pathlib import Path

import pandas as pd

ANNOT_COLS = ["gene_name", "seqnames", "start", "end", "gene_length", "gene_id_full", "gene_type"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tpm_dir", default="/storage/group/dxl46/default/private/datasets_refs/sle_eqtls/tpm_processed")
    p.add_argument("--tss", default="/storage/work/hvw5476/rotation/data/scprediXcan_ref/coding_gene_biomart_TSS_dictionary.csv")
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/targets")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tss = pd.read_csv(args.tss, index_col=0)
    genes = tss.rename(columns={"external_gene_name": "gene_name"})
    genes["chromo"] = genes["TSS_enformer_input"].str.split("_").str[0]
    genes = genes.dropna(subset=["gene_name"]).drop_duplicates("gene_name")[["gene_name", "chromo"]]
    print(f"[INFO] reference genes: {len(genes)}")

    summary = []
    for f in sorted(Path(args.tpm_dir).glob("*_tpm.txt")):
        ct = f.name.replace("_tpm.txt", "")
        tpm = pd.read_csv(f)
        sample_cols = [c for c in tpm.columns if c not in ANNOT_COLS]
        tpm = tpm.dropna(subset=["gene_name"]).drop_duplicates("gene_name")
        mean_exp = tpm.set_index("gene_name")[sample_cols].mean(axis=1).rename("mean_expression")

        df = genes.merge(mean_exp, left_on="gene_name", right_index=True, how="left")
        n_found = int(df["mean_expression"].notna().sum())
        df["mean_expression"] = df["mean_expression"].fillna(0).rank(method="average", pct=True)
        df.to_csv(outdir / f"{ct}.csv", index=False)

        summary.append({"celltype": ct, "n_individuals": len(sample_cols),
                        "n_genes_in_tpm": len(tpm), "n_ref_genes_found": n_found,
                        "n_ref_genes": len(df)})
        print(f"[DONE] {ct}: {len(sample_cols)} individuals, {n_found}/{len(df)} reference genes found")

    pd.DataFrame(summary).to_csv(outdir / "targets_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
