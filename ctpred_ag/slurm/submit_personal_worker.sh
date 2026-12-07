#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.err
#SBATCH --time=1:30:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

# Shared-queue worker: finishes any unclaimed AlphaGenome genes first, then
# Enformer genes. Any number of workers on any GPU type can run at once.
#   sbatch --account=... --partition=... --gres=gpu:a100:1 --job-name=pworker slurm/submit_personal_worker.sh [enformer_skip_task]
SKIP=${1:-}
cd /storage/work/hvw5476/rotation/ctpred_ag
nvidia-smi -L
/storage/work/hvw5476/envs/alphagenome/bin/python scripts/09_ag_personal_features.py --queue --batch_size 4
/storage/work/hvw5476/envs/enformer/bin/python scripts/10_enformer_personal_features.py --mode personal --queue \
  ${SKIP:+--skip_task $SKIP} --batch_size 2
