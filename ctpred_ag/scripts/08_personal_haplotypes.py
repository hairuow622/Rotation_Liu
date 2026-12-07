#!/usr/bin/env python3
"""Extract per-gene phased haplotypes of the SLE cohort.

For every gene, all phased SNVs inside the widest model input window
(Enformer, 393,216 bp centered on the TSS) are stored as a haplotype matrix.
The feature scripts cut their own window from it, check REF against the
fasta, and deduplicate haplotypes.

Window convention (same as 02_ag_tss_features.py): 0-based start =
tss - 1 - L // 2, so the TSS is at index L // 2 of the sequence.

Output: <outdir>/<gene>.npz with
  samples (N,), pos (V,) 1-based hg38, ref (V,), alt (V,),
  H (2N, V) uint8 alt-allele indicator; rows 2i and 2i+1 are the two
  haplotypes of sample i.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 393_216


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genes", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv")
    p.add_argument("--vcf", default="/storage/work/hvw5476/rotation/ctpred_ag/genotype/phased_chr{c}.vcf.gz")
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/genotype/haplotypes")
    args = p.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    genes = pd.read_csv(args.genes, sep="\t")
    rows = []
    for g in genes.itertuples():
        c = g.chrom.replace("chr", "")
        vcf = args.vcf.format(c=c)
        start1 = int(g.tss) - WINDOW // 2          # 1-based first base of the window
        end1 = start1 + WINDOW - 1
        samples = subprocess.run(f"bcftools query -l {vcf}", shell=True, check=True, capture_output=True,
                                 text=True).stdout.split()
        txt = subprocess.run(f"bcftools query -r {c}:{start1}-{end1} -f '%POS\\t%REF\\t%ALT[\\t%GT]\\n' {vcf}",
                             shell=True, check=True, capture_output=True, text=True).stdout
        pos, ref, alt, H = [], [], [], []
        for line in txt.splitlines():
            f = line.split("\t")
            gts = f[3:]
            if any("|" not in x for x in gts):
                continue
            pos.append(int(f[0]))
            ref.append(f[1])
            alt.append(f[2])
            H.append([int(a) for x in gts for a in x.split("|")])
        H = np.asarray(H, np.uint8).T if H else np.zeros((2 * len(samples), 0), np.uint8)
        np.savez(out / f"{g.gene_name}.npz", samples=np.asarray(samples), pos=np.asarray(pos, np.int64),
                 ref=np.asarray(ref), alt=np.asarray(alt), H=H)
        n_unique = len(np.unique(H, axis=0)) if H.shape[1] else 1
        rows.append({"gene_name": g.gene_name, "n_variants": H.shape[1], "n_unique_haplotypes": n_unique,
                     "n_haplotypes": H.shape[0]})
        print(f"[INFO] {g.gene_name}: {H.shape[1]} SNVs, {n_unique}/{H.shape[0]} unique haplotypes", flush=True)
    pd.DataFrame(rows).to_csv(out.parent / "haplotype_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
