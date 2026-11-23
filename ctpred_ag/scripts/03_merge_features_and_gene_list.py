#!/usr/bin/env python3
"""Merge AlphaGenome chunk outputs and write the shared gene list.

Gene list = genes in the Enformer feature file, intersected with the TSS
dictionary genes on chromosomes present in the FASTA, and (once available)
intersected with genes successfully scored by AlphaGenome. Both ctPred runs
use this exact list so they train and test on identical genes.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--enformer", default="/storage/work/hvw5476/rotation/data/scprediXcan_ref/Gene_epigenomics_v0.csv")
    p.add_argument("--tss", default="/storage/work/hvw5476/rotation/data/scprediXcan_ref/coding_gene_biomart_TSS_dictionary.csv")
    p.add_argument("--fai", default="/storage/work/hvw5476/rotation/data/ref/GRCh38.p13.genome.fa.fai")
    p.add_argument("--ag_dir", default="/storage/work/hvw5476/rotation/ctpred_ag/features/alphagenome")
    p.add_argument("--n_chunks", type=int, default=0, help="expected number of AG chunks; 0 = skip AG merge")
    p.add_argument("--out_gene_list", required=True)
    args = p.parse_args()

    enf_genes = pd.read_csv(args.enformer, usecols=["gene_name"])["gene_name"].dropna().drop_duplicates()
    chroms = set(pd.read_csv(args.fai, sep="\t", header=None)[0])
    tss = pd.read_csv(args.tss, index_col=0).dropna(subset=["external_gene_name"])
    tss = tss[tss["TSS_enformer_input"].str.split("_").str[0].isin(chroms)]
    genes = set(enf_genes) & set(tss["external_gene_name"])
    print(f"[INFO] Enformer genes {len(enf_genes)}; TSS genes {tss['external_gene_name'].nunique()}; "
          f"intersection {len(genes)}")

    if args.n_chunks:
        ag_dir = Path(args.ag_dir)
        parts = [ag_dir / "chunks" / f"ag_tss.chunk{i}of{args.n_chunks}.npz" for i in range(1, args.n_chunks + 1)]
        missing = [str(x) for x in parts if not x.exists()]
        if missing:
            raise FileNotFoundError(f"missing AG chunks: {missing}")
        zs = [np.load(x) for x in parts]
        zs = [z for z in zs if z["X"].size]
        ag_genes = np.concatenate([z["genes"] for z in zs])
        X = np.vstack([z["X"] for z in zs])
        np.savez(ag_dir / "ag_tss_features.npz", genes=ag_genes, X=X)
        print(f"[DONE] merged AlphaGenome features: {X.shape} -> {ag_dir / 'ag_tss_features.npz'}")
        genes &= set(ag_genes)
        print(f"[INFO] after intersecting with AlphaGenome genes: {len(genes)}")

    Path(args.out_gene_list).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_gene_list).write_text("\n".join(sorted(genes)) + "\n")
    print(f"[DONE] {args.out_gene_list}: {len(genes)} genes")


if __name__ == "__main__":
    main()
