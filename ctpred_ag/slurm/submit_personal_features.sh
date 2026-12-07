#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%A_%a.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%A_%a.err
#SBATCH --time=8:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_cr_default
#SBATCH --partition=standard
#SBATCH --gres=gpu:a100:1

# Usage (array size = number of tasks):
#   sbatch --array=1-6 --job-name=pers_ag  slurm/submit_personal_features.sh ag 6
#   sbatch --array=1-6 --job-name=pers_enf slurm/submit_personal_features.sh enformer 6
MODEL=$1
N_TASKS=$2
cd /storage/work/hvw5476/rotation/ctpred_ag

if [ "$MODEL" == "ag" ]; then
  /storage/work/hvw5476/envs/alphagenome/bin/python scripts/09_ag_personal_features.py --n_tasks ${N_TASKS} --task_index ${SLURM_ARRAY_TASK_ID} --batch_size 4
else
  /storage/work/hvw5476/envs/enformer/bin/python scripts/10_enformer_personal_features.py --mode personal \
    --n_tasks ${N_TASKS} --task_index ${SLURM_ARRAY_TASK_ID} --batch_size 2
fi
