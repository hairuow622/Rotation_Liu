#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.err
#SBATCH --job-name=eval_lctpred
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_sc_default
#SBATCH --partition=sla-prio

# Cross-individual test of l-ctPred in SLE: predict from SNP weights, then the
# same evaluation as stage 2 (13/14), then compare with ctPred (17).
set -euo pipefail
cd /storage/work/hvw5476/rotation/ctpred_ag
P=/storage/work/hvw5476/envs/alphagenome/bin/python
RES=results/personal_test_lctpred
mkdir -p $RES
ln -sfn ../personal_test/observed $RES/observed   # same observed expression as the ctPred test
$P scripts/16_predict_lctpred.py --outdir $RES
$P scripts/13_eval_cross_individual.py --resdir $RES --genes gene_lists/stage2_test_genes_eval.tsv
$P scripts/14_plot_cross_individual.py --resdir $RES --out figures/stage2_test_lctpred_cross_individual.png
$P scripts/17_compare_lctpred.py
