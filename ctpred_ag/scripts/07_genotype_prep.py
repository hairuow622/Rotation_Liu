#!/usr/bin/env python3
"""Prepare phased hg38 genotypes of the SLE cohort around the stage-2 genes.

Steps:
  1. Regions: TSS +/- 250 kb (hg38) of every gene in the gene list, merged.
  2. Lift the hg19 array SNPs on the needed chromosomes to hg38 and keep those
     inside the regions.
  3. Align alleles to the 1000G hg38 panel (biallelic SNVs where every panel
     genotype is phased and non-missing): keep SNPs whose alleles match the
     panel directly or after a strand flip; drop palindromic (A/T, C/G) SNPs
     and SNPs absent from the panel.
  4. Split samples by genotyping array. The merged plink file comes from two
     arrays, so each sample is missing nearly all SNPs of the other array; a
     sample's missingness on the "array-2" SNP set separates the batches.
  5. Per batch: QC (call rate >= 0.95, MAF >= 0.01, HWE p >= 1e-6), export
     with the panel REF allele, then phase + impute with Beagle 5 against the
     1000G panel (all 2,504 samples; the cohort is mixed-ancestry).
  6. Keep biallelic SNVs with DR2 >= 0.8 in both batches, merge batches, and
     keep MAF >= 0.01.

Output: <outdir>/phased_chr<c>.vcf.gz (+ .csi), one per chromosome.
"""

import argparse
import gzip
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from pyliftover import LiftOver

GENO = "/storage/group/dxl46/default/private/datasets_refs/GSE174188_scRNASeq_SLE/plink/filtered_dbgap_merged"
LMISS = "/storage/group/dxl46/default/private/datasets_refs/GSE174188_scRNASeq_SLE/QC/filtered_dbgap_merged_dbGaPQC.lmiss"
REF_VCF = "/storage/group/dxl46/default/private/datasets_refs/1000G/hg38/ALL.chr{c}_GRCh38.genotypes.20170504.vcf.gz"
CHAIN = "/storage/work/hvw5476/rotation/data/ref/hg19ToHg38.over.chain.gz"
MAP = "/storage/work/hvw5476/rotation/data/ref/maps/no_chr_in_chrom_field/plink.chr{c}.GRCh38.map"
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def sh(cmd):
    print("[CMD]", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def merged_regions(genes, flank):
    rows = []
    for chrom, d in genes.groupby("chrom"):
        iv = sorted((max(1, t - flank), t + flank) for t in d["tss"])
        cur = list(iv[0])
        for s, e in iv[1:]:
            if s <= cur[1]:
                cur[1] = max(cur[1], e)
            else:
                rows.append((chrom, *cur))
                cur = [s, e]
        rows.append((chrom, *cur))
    return pd.DataFrame(rows, columns=["chrom", "start", "end"])


def in_regions(chrom, pos, regions):
    keep = np.zeros(len(pos), bool)
    for _, r in regions[regions["chrom"] == chrom].iterrows():
        keep |= (pos >= r.start) & (pos <= r.end)
    return keep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genes", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv")
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/genotype")
    p.add_argument("--flank", type=int, default=250_000)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--dr2", type=float, default=0.8)
    p.add_argument("--maf", type=float, default=0.01)
    args = p.parse_args()

    out = Path(args.outdir)
    (out / "work").mkdir(parents=True, exist_ok=True)
    w = out / "work"

    genes = pd.read_csv(args.genes, sep="\t")
    regions = merged_regions(genes, args.flank)
    regions["c"] = regions["chrom"].str.replace("chr", "")
    regions.to_csv(out / "regions_hg38.tsv", sep="\t", index=False)
    chroms = sorted(regions["c"].unique(), key=int)
    print(f"[INFO] {len(regions)} merged regions, {(regions.end - regions.start).sum() / 1e6:.1f} Mb on chr {chroms}")

    # 1000G panel sites in the regions
    panel = {}
    for c in chroms:
        reg = w / f"regions_chr{c}.txt"
        regions.loc[regions.c == c, ["c", "start", "end"]].to_csv(reg, sep="\t", header=False, index=False)
        ref = w / f"ref_chr{c}.vcf.gz"
        if not ref.exists():
            sh(f"bcftools view -R {reg} -m2 -M2 -v snps -p -g ^miss {REF_VCF.format(c=c)} -Oz -o {ref} && "
               f"bcftools index -f {ref}")
        q = subprocess.run(f"bcftools query -f '%POS\\t%REF\\t%ALT\\n' {ref}", shell=True, check=True,
                           capture_output=True, text=True, executable="/bin/bash").stdout
        s = pd.read_csv(pd.io.common.StringIO(q), sep="\t", names=["pos", "ref", "alt"])
        # The 1000G GRCh38 release has a few duplicated records (same pos/ref/alt), which make
        # Beagle abort with "Duplicate marker". Drop every record at a duplicated position.
        dups = s.loc[s.duplicated("pos", keep=False), "pos"].unique()
        if len(dups):
            dfile = w / f"ref_chr{c}.dups.txt"
            pd.DataFrame({"c": c, "pos": sorted(dups)}).to_csv(dfile, sep="\t", header=False, index=False)
            print(f"[INFO] panel chr{c}: removing {len(dups)} duplicated positions", flush=True)
            sh(f"bcftools view -T ^{dfile} {ref} -Oz -o {ref}.tmp.vcf.gz && mv {ref}.tmp.vcf.gz {ref} && "
               f"bcftools index -f {ref}")
        s = s.drop_duplicates("pos", keep=False)
        panel[c] = s.set_index("pos")
        print(f"[INFO] panel chr{c}: {len(s)} biallelic SNVs")

    # liftover + allele alignment of array SNPs
    bim = pd.read_csv(GENO + ".bim", sep=r"\s+", names=["chr", "id", "cm", "pos", "a1", "a2"], dtype={"chr": str})
    bim = bim[bim["chr"].isin(chroms)].copy()
    lo = LiftOver(CHAIN)
    new = []
    for c, ps in zip(bim["chr"], bim["pos"]):
        r = lo.convert_coordinate(f"chr{c}", int(ps) - 1)
        new.append(r[0][1] + 1 if r and len(r) == 1 and r[0][0] == f"chr{c}" else -1)
    bim["pos38"] = new
    bim = bim[bim["pos38"] > 0]
    keep_rows, flips, refs = [], [], []
    for c in chroms:
        b = bim[bim["chr"] == c]
        b = b[in_regions(f"chr{c}", b["pos38"].to_numpy(), regions)]
        pc = panel[c]
        for r in b.itertuples():
            if r.pos38 not in pc.index or r.a1 not in COMP or r.a2 not in COMP:
                continue
            if {r.a1, r.a2} in ({"A", "T"}, {"C", "G"}):
                continue
            pr, pa = pc.at[r.pos38, "ref"], pc.at[r.pos38, "alt"]
            if {r.a1, r.a2} == {pr, pa}:
                flip = False
            elif {COMP[r.a1], COMP[r.a2]} == {pr, pa}:
                flip = True
            else:
                continue
            keep_rows.append(r.id)
            refs.append((r.id, pr))
            if flip:
                flips.append(r.id)
    bim = bim.set_index("id").loc[keep_rows].reset_index()
    print(f"[INFO] array SNPs kept after liftover/alignment: {len(bim)} ({len(flips)} strand-flipped)")
    pd.Series(keep_rows).to_csv(w / "keep_snps.txt", index=False, header=False)
    pd.Series(flips, dtype=str).to_csv(w / "flip_snps.txt", index=False, header=False)
    pd.DataFrame(refs).to_csv(w / "ref_alleles.txt", sep="\t", index=False, header=False)
    bim[["id", "pos38"]].to_csv(w / "pos38.txt", sep="\t", index=False, header=False)

    # sample batches from missingness on the high-missing ("array-2") SNPs
    lm = pd.read_csv(LMISS, sep=r"\s+")
    hi = lm.loc[(lm["F_MISS"] > 0.6) & lm["CHR"].astype(str).isin(chroms), "SNP"]
    hi.to_csv(w / "hi_snps.txt", index=False, header=False)
    sh(f"plink --bfile {GENO} --extract {w}/hi_snps.txt --missing --out {w}/batch_miss --allow-no-sex > /dev/null")
    im = pd.read_csv(w / "batch_miss.imiss", sep=r"\s+")
    im["batch"] = np.where(im["F_MISS"] < 0.5, "arr2", "arr1")
    print("[INFO] per-sample missingness on array-2 SNPs:",
          np.histogram(im["F_MISS"], bins=[0, .1, .3, .5, .7, .9, 1.01])[0].tolist())
    print("[INFO] batch sizes:", im["batch"].value_counts().to_dict())
    im[["FID", "IID", "F_MISS", "batch"]].to_csv(out / "sample_batches.tsv", sep="\t", index=False)

    batch_vcfs = {}
    for bname, d in im.groupby("batch"):
        d[["FID", "IID"]].to_csv(w / f"{bname}.keep", sep="\t", index=False, header=False)
        pre = w / f"{bname}"
        sh(f"plink --bfile {GENO} --keep {w}/{bname}.keep --extract {w}/keep_snps.txt --flip {w}/flip_snps.txt "
           f"--geno 0.05 --maf {args.maf} --hwe 1e-6 --update-map {w}/pos38.txt --make-bed --out {pre}_qc "
           f"--allow-no-sex > /dev/null")
        sh(f"plink2 --bfile {pre}_qc --ref-allele force {w}/ref_alleles.txt 2 1 --export vcf bgz id-paste=iid "
           f"--out {pre}_qc > /dev/null")
        sh(f"bcftools sort {pre}_qc.vcf.gz -Oz -o {pre}_qc.sorted.vcf.gz && bcftools index -f {pre}_qc.sorted.vcf.gz")
        n_snp = int(subprocess.run(f"bcftools index -n {pre}_qc.sorted.vcf.gz", shell=True, capture_output=True,
                                   text=True).stdout.strip())
        print(f"[INFO] batch {bname}: {len(d)} samples, {n_snp} SNPs after QC")
        for c in chroms:
            gt = w / f"{bname}_chr{c}.vcf.gz"
            sh(f"bcftools view -r {c} {pre}_qc.sorted.vcf.gz -Oz -o {gt} && bcftools index -f {gt}")
            imp = w / f"{bname}_chr{c}.imp"
            if not Path(f"{imp}.vcf.gz").exists():
                sh(f"beagle -Xmx24g gt={gt} ref={w}/ref_chr{c}.vcf.gz map={MAP.format(c=c)} out={imp} "
                   f"nthreads={args.threads} > /dev/null")
            filt = w / f"{bname}_chr{c}.dr2.vcf.gz"
            sh(f"bcftools index -f {imp}.vcf.gz && bcftools view -i 'INFO/DR2>={args.dr2}' -m2 -M2 -v snps "
               f"{imp}.vcf.gz -Oz -o {filt} && bcftools index -f {filt}")
            batch_vcfs.setdefault(c, []).append(filt)

    for c in chroms:
        a, b = batch_vcfs[c]
        isec = w / f"isec_chr{c}"
        sh(f"bcftools isec -n=2 -w1 -c none {a} {b} -Oz -o {isec}_a.vcf.gz && bcftools index -f {isec}_a.vcf.gz")
        sh(f"bcftools isec -n=2 -w1 -c none {b} {a} -Oz -o {isec}_b.vcf.gz && bcftools index -f {isec}_b.vcf.gz")
        final = out / f"phased_chr{c}.vcf.gz"
        sh(f"bcftools merge {isec}_a.vcf.gz {isec}_b.vcf.gz -Ou | bcftools annotate -x INFO -Ou | "
           f"bcftools +fill-tags -Ou -- -t AF,MAF | bcftools view -q {args.maf}:minor -Oz -o {final} && "
           f"bcftools index -f {final}")
        n = subprocess.run(f"bcftools index -n {final}", shell=True, capture_output=True, text=True).stdout.strip()
        print(f"[DONE] {final}: {n} SNVs")


if __name__ == "__main__":
    main()
