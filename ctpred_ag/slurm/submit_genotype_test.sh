#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.err
#SBATCH --job-name=geno_test
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --account=dxl46_sc_default
#SBATCH --partition=sla-prio

# Liftover, phase and impute the SLE genotypes across all stage-2 test genes
# (chr5, 12, 20), then extract per-gene haplotype matrices.
export PATH=/storage/work/hvw5476/envs/genotools/bin:$PATH
cd /storage/work/hvw5476/rotation/ctpred_ag
PY=/storage/work/hvw5476/envs/genotools/bin/python

$PY scripts/07_genotype_prep.py --genes gene_lists/stage2_test_genes.tsv --outdir genotype_test --threads 8
$PY scripts/08_personal_haplotypes.py --genes gene_lists/stage2_test_genes.tsv \
  --vcf genotype_test/phased_chr{c}.vcf.gz --outdir genotype_test/haplotypes
