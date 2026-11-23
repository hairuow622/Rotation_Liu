#!/bin/bash
#SBATCH --job-name=ag_tss
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/ag_tss_%A_%a.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/ag_tss_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_cr_default
#SBATCH --partition=standard
#SBATCH --gres=gpu:a100:1
#SBATCH --array=1-10

# One array task = one chunk of genes. N_CHUNKS must match the --array range.
# Usage: sbatch --export=ALL,SEQ_LEN=100KB,OUTDIR=<dir> slurm/submit_ag_features.sh
N_CHUNKS=10
SEQ_LEN=${SEQ_LEN:-1MB}
OUTDIR=${OUTDIR:-/storage/work/hvw5476/rotation/ctpred_ag/features/alphagenome}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate /storage/work/hvw5476/envs/alphagenome
export TF_ENABLE_ONEDNN_OPTS=0
eval "$(grep -E '^export KAGGLE' ~/.bashrc)"

python /storage/work/hvw5476/rotation/ctpred_ag/scripts/02_ag_tss_features.py \
  --n_chunks ${N_CHUNKS} \
  --chunk_index ${SLURM_ARRAY_TASK_ID} \
  --sequence_length ${SEQ_LEN} \
  --outdir ${OUTDIR} \
  --window_bp 512
