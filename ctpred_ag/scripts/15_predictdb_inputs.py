#!/usr/bin/env python3
"""Inputs for PredictDb-nextflow to linearize ctPred into l-ctPred on the SLE cohort.

For each of the 2,385 test-chromosome genes, PredictDb fits an elastic net that
predicts the ctPred-predicted expression of the 258 SLE individuals from their
cis SNP dosages. One expression file per (sequence model, cell type).

Outputs under <outdir>/:
  gene_annot.txt         chr gene_id gene_name start end gene_type (already parsed,
                         so the pipeline copies it). start = end = TSS, so the
                         pipeline's +-1 Mb window is centred on the TSS that
                         ctPred looks at.
  snp_annot.txt          chr pos varID ref alt num_alt rsid (rsid must be column 7)
  genotype.txt           varID x samples, ALT allele count 0/1/2 from the phased
                         hard calls (the same haplotypes ctPred saw)
  samples.tsv            pipeline sample ID (S001...) <-> SLE IID
  expr/<run>_<ct>.txt    NAME (gene_id) x samples, rank-based inverse normal
                         transform per gene; genes constant across individuals in any
                         run or cell type are dropped, so all 22 files share one gene list
Sample IDs are renamed to S001... because the pipeline reads files with R's
read.table(header = TRUE), which rewrites IDs such as "1004_1004" to "X1004_1004".
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path("/storage/work/hvw5476/rotation/ctpred_ag")
TSS = "/storage/work/hvw5476/rotation/data/scprediXcan_ref/coding_gene_biomart_TSS_dictionary.csv"
BCFTOOLS = "/storage/work/hvw5476/envs/genotools/bin/bcftools"
CELLTYPES = ["B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"]
RUNS = ["enformer", "ag100kb"]


def int_transform(x):
    r = rankdata(x)
    return norm.ppf((r - 0.5) / len(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genes", default=str(ROOT / "gene_lists/stage2_test_genes.tsv"))
    p.add_argument("--vcf", default=str(ROOT / "genotype_test/phased_chr{c}.vcf.gz"))
    p.add_argument("--preddir", default=str(ROOT / "results/personal_test"))
    p.add_argument("--outdir", default=str(ROOT / "predictdb/inputs"))
    args = p.parse_args()
    out = Path(args.outdir)
    (out / "expr").mkdir(parents=True, exist_ok=True)

    genes = pd.read_csv(args.genes, sep="\t")
    tss = pd.read_csv(TSS, index_col=0).dropna(subset=["external_gene_name"]).drop_duplicates("external_gene_name")
    ens = tss.set_index("external_gene_name")["ensembl_gene_id"]
    genes["gene_id"] = genes["gene_name"].map(ens)
    assert genes["gene_id"].notna().all() and genes["gene_id"].is_unique
    chroms = sorted(genes["chrom"].str.replace("chr", "").astype(int).unique())

    ga = pd.DataFrame({"chr": genes["chrom"].str.replace("chr", "").astype(int), "gene_id": genes["gene_id"],
                       "gene_name": genes["gene_name"], "start": genes["tss"], "end": genes["tss"],
                       "gene_type": "protein_coding"})
    ga.to_csv(out / "gene_annot.txt", sep="\t", index=False)

    # samples
    iids = subprocess.run([BCFTOOLS, "query", "-l", args.vcf.format(c=chroms[0])], check=True,
                          capture_output=True, text=True).stdout.split()
    sid = [f"S{i + 1:03d}" for i in range(len(iids))]
    pd.DataFrame({"sample": sid, "iid": iids}).to_csv(out / "samples.tsv", sep="\t", index=False)

    # genotype + SNP annotation
    n_snp = 0
    with open(out / "genotype.txt", "w") as gf, open(out / "snp_annot.txt", "w") as sf:
        gf.write("varID\t" + "\t".join(sid) + "\n")
        sf.write("chr\tpos\tvarID\tref_vcf\talt_vcf\tnum_alt_per_site\trsid\n")
        for c in chroms:
            vcf = args.vcf.format(c=c)
            assert subprocess.run([BCFTOOLS, "query", "-l", vcf], capture_output=True, text=True).stdout.split() == iids
            proc = subprocess.Popen([BCFTOOLS, "query", "-f", "%CHROM\t%POS\t%ID\t%REF\t%ALT[\t%GT]\n", vcf],
                                    stdout=subprocess.PIPE, text=True)
            for line in proc.stdout:
                f = line.rstrip("\n").split("\t")
                ch, pos, rsid, ref, alt = f[:5]
                if len(ref) != 1 or len(alt) != 1:
                    continue
                gt = f[5:]
                dos = [str(int(g[0]) + int(g[2])) for g in gt]
                var = f"{ch}_{pos}_{ref}_{alt}_b38"
                gf.write(var + "\t" + "\t".join(dos) + "\n")
                sf.write(f"{ch}\t{pos}\t{var}\t{ref}\t{alt}\t1\t{rsid if rsid != '.' else var}\n")
                n_snp += 1
            assert proc.wait() == 0
    print(f"[INFO] genotype: {n_snp} SNVs x {len(sid)} samples on chr {chroms}", flush=True)

    # expression: one file per (run, cell type)
    # The pipeline draws CV folds gene by gene in file order, so every file gets the
    # same genes in the same order (those non-constant in every run and cell type):
    # with the fixed seed, Enformer and AlphaGenome are then fitted on identical folds.
    name2id = dict(zip(genes["gene_name"], genes["gene_id"]))
    preds = {}
    keep = pd.Series(True, index=genes["gene_name"])
    for run in RUNS:
        for ct in CELLTYPES:
            pr = pd.read_csv(Path(args.preddir) / run / f"pred_{ct}.tsv", sep="\t", index_col=0)
            pr = pr.reindex(index=genes["gene_name"], columns=iids)
            keep &= pr.notna().all(axis=1) & (pr.nunique(axis=1) > 1)
            preds[run, ct] = pr
    rows = []
    for run in RUNS:
        for ct in CELLTYPES:
            pr = preds[run, ct][keep]
            x = np.vstack([int_transform(v) for v in pr.to_numpy()])
            df = pd.DataFrame(x, columns=sid)
            df.insert(0, "NAME", [name2id[g] for g in pr.index])
            df.to_csv(out / "expr" / f"{run}_{ct}.txt", sep="\t", index=False, float_format="%.6f")
            rows.append({"run": run, "celltype": ct, "n_genes": int(keep.sum()), "n_dropped": int((~keep).sum())})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "expr_summary.tsv", sep="\t", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
