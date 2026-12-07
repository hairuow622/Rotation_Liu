#!/usr/bin/env python3
"""Predict SLE individuals' expression with the l-ctPred (PredictDb) models.

For every (sequence model, cell type) database, predicted expression of gene g
for individual i = sum over the model's SNPs of weight x dosage, where dosage
is the count of the database's effect allele (the VCF ALT allele, as in
predictdb/inputs/genotype.txt).

The models were fitted on these same 258 individuals, but only to reproduce
ctPred's predictions from genotype; observed expression was never used, so the
cross-individual test against observed expression stays fair.

Outputs: <outdir>/<run>/pred_<celltype>.tsv (gene_name x SLE IID), in the same
layout as 11_predict_personal.py, so 13_eval_cross_individual.py runs unchanged.
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/storage/work/hvw5476/rotation/ctpred_ag")
CELLTYPES = ["B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"]
RUNS = ["enformer", "ag100kb"]


def load_db(path):
    with sqlite3.connect(path) as c:
        w = pd.read_sql("select gene, varID, eff_allele, weight from weights", c)
        e = pd.read_sql("select gene, genename from extra", c)
    return w, dict(zip(e["gene"], e["genename"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdb", default=str(ROOT / "predictdb"))
    p.add_argument("--outdir", default=str(ROOT / "results/personal_test_lctpred"))
    args = p.parse_args()
    pdb = Path(args.pdb)

    dbs = {(r, ct): pdb / f"results/{r}_{ct}/filtered_db/predict_db_{r}_{ct}_filtered.db"
           for r in RUNS for ct in CELLTYPES}
    weights = {k: load_db(v) for k, v in dbs.items()}
    need = set().union(*(set(w["varID"]) for w, _ in weights.values()))
    print(f"[INFO] {len(need)} distinct SNPs across all models", flush=True)

    snp = pd.read_csv(pdb / "inputs/snp_annot.txt", sep="\t", usecols=["varID", "alt_vcf"]).set_index("varID")
    rows, ids = [], []
    with open(pdb / "inputs/genotype.txt") as f:
        samples = f.readline().rstrip("\n").split("\t")[1:]
        for line in f:
            v, rest = line.split("\t", 1)
            if v in need:
                ids.append(v)
                rows.append(np.fromstring(rest, sep="\t", dtype=np.float32))
    G = pd.DataFrame(np.vstack(rows), index=ids, columns=samples)
    sm = pd.read_csv(pdb / "inputs/samples.tsv", sep="\t")
    G.columns = G.columns.map(dict(zip(sm["sample"], sm["iid"])))
    print(f"[INFO] genotype loaded: {G.shape}", flush=True)

    for (run, ct), (w, names) in weights.items():
        assert w["varID"].isin(G.index).all(), "weight SNP missing from genotype"
        assert (w["eff_allele"].to_numpy() == snp.loc[w["varID"], "alt_vcf"].to_numpy()).all(), \
            "effect allele is not the ALT allele"
        genes = w["gene"].unique()
        gi = pd.Index(genes).get_indexer(w["gene"])
        W = np.zeros((len(genes), len(G)), np.float64)
        np.add.at(W, (gi, G.index.get_indexer(w["varID"])), w["weight"].to_numpy())
        pred = pd.DataFrame(W @ G.to_numpy(np.float64), index=[names[g] for g in genes], columns=G.columns)
        out = Path(args.outdir) / run
        out.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out / f"pred_{ct}.tsv", sep="\t", float_format="%.8g")
        print(f"[INFO] {run} {ct}: {len(genes)} genes, {len(w)} weights", flush=True)


if __name__ == "__main__":
    main()
