#!/usr/bin/env python3
"""Gene list for the full stage-2 run: every stage-1 gene on the test chromosomes.

The 104 known eGenes keep their existing priority (1-104) so the strongest
signals stay first; the remaining test-chromosome genes follow, ordered by
chromosome and TSS. Output columns match what 07/08/09/10 expect.
"""

import numpy as np
import pandas as pd

TSS = "/storage/work/hvw5476/rotation/data/scprediXcan_ref/coding_gene_biomart_TSS_dictionary.csv"
SHARED = "/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/genes_shared_final.txt"
EGENES = "/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv"
OUT = "/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_test_genes.tsv"
TEST = ["chr5", "chr12", "chr20"]

shared = {g.strip() for g in open(SHARED) if g.strip()}
tss = pd.read_csv(TSS, index_col=0).dropna(subset=["external_gene_name"]).drop_duplicates("external_gene_name")
tss["chrom"] = tss["TSS_enformer_input"].str.split("_").str[0]
tss = tss[tss["chrom"].isin(TEST) & tss["external_gene_name"].isin(shared)]
tss = tss.set_index("external_gene_name")[["chrom", "transcription_start_site"]].rename(
    columns={"transcription_start_site": "tss"})

eg = pd.read_csv(EGENES, sep="\t").set_index("gene_name")["priority"]
tss["priority"] = tss.index.map(eg)
rest = tss["priority"].isna()
order = tss[rest].sort_values(["chrom", "tss"]).index
tss.loc[order, "priority"] = np.arange(int(eg.max()) + 1, int(eg.max()) + 1 + rest.sum())
tss["priority"] = tss["priority"].astype(int)

out = tss.sort_values("priority").reset_index().rename(columns={"external_gene_name": "gene_name"})
out.to_csv(OUT, sep="\t", index=False)
print(f"[DONE] {OUT}: {len(out)} genes, {(~rest).sum()} eGenes first; chroms {out['chrom'].value_counts().to_dict()}")

flank = 250_000
total = 0
for chrom, d in out.groupby("chrom"):
    iv = sorted((max(1, t - flank), t + flank) for t in d["tss"])
    cur, n = list(iv[0]), 0
    for s, e in iv[1:]:
        if s <= cur[1]:
            cur[1] = max(cur[1], e)
        else:
            n += cur[1] - cur[0]
            cur = [s, e]
    total += n + cur[1] - cur[0]
print(f"[INFO] TSS +/- {flank} bp merges to {total / 1e6:.0f} Mb")
