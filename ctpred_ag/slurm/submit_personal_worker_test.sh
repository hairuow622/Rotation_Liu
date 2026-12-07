#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%A_%a.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%A_%a.err
#SBATCH --job-name=pers_test
#SBATCH --time=4-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_cr_default
#SBATCH --partition=standard
#SBATCH --gres=gpu:a100:1

# One worker of the full test-chromosome run. With --queue, every worker claims
# the next unfinished gene, so the array can be any size and can be extended by
# submitting more copies. Genes already done (the 104 eGenes) are skipped.
export KAGGLEHUB_CACHE=/storage/work/hvw5476/kagglehub
cd /storage/work/hvw5476/rotation/ctpred_ag
GENES=gene_lists/stage2_test_genes.tsv
HAP=genotype_test/haplotypes
nvidia-smi -L
/storage/work/hvw5476/envs/alphagenome/bin/python scripts/09_ag_personal_features.py \
  --queue --batch_size 4 --genes $GENES --hapdir $HAP
/storage/work/hvw5476/envs/enformer/bin/python scripts/10_enformer_personal_features.py \
  --mode personal --queue --batch_size 2 --genes $GENES --hapdir $HAP
