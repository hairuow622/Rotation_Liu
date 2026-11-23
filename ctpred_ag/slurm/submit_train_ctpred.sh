#!/bin/bash
#SBATCH --job-name=ctpred
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/ctpred_%x_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/ctpred_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_cr_default
#SBATCH --partition=standard
#SBATCH --gres=gpu:a100:1

# Usage:
#   sbatch --job-name=enformer slurm/submit_train_ctpred.sh enformer <feature_file> <gene_list> [run_name]
#   sbatch --job-name=alphagenome slurm/submit_train_ctpred.sh alphagenome <feature_file> <gene_list> [run_name]
FEATURE_SET=$1
FEATURE_FILE=$2
GENE_LIST=$3
RUN_NAME=${4:-$1}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate /storage/work/hvw5476/envs/alphagenome

python /storage/work/hvw5476/rotation/ctpred_ag/scripts/04_train_ctpred.py \
  --feature_set ${FEATURE_SET} \
  --feature_file ${FEATURE_FILE} \
  --gene_list ${GENE_LIST} \
  --run_name ${RUN_NAME}
