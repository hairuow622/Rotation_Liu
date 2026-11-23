#!/bin/bash
#SBATCH --job-name=alphagenome
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/ctpred_alphagenome_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/ctpred_alphagenome_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_cr_default
#SBATCH --partition=standard
#SBATCH --gres=gpu:a100:1

# Submit with: sbatch --dependency=afterok:<ag_array_jobid> slurm/submit_merge_and_train_ag.sh
# Other window sizes:
#   sbatch --dependency=afterok:<jobid> --export=ALL,AG_DIR=<dir>,RUN_NAME=alphagenome_100kb,GENE_LIST_NAME=genes_shared_ag100kb.txt \
#     slurm/submit_merge_and_train_ag.sh
set -euo pipefail
N_CHUNKS=10
ROOT=/storage/work/hvw5476/rotation/ctpred_ag
ENF=/storage/work/hvw5476/rotation/data/scprediXcan_ref/Gene_epigenomics_v0.csv
AG_DIR=${AG_DIR:-${ROOT}/features/alphagenome}
RUN_NAME=${RUN_NAME:-alphagenome}
AG=${AG_DIR}/ag_tss_features.npz
PRELIM=${ROOT}/gene_lists/genes_enformer_tss.txt
FINAL=${ROOT}/gene_lists/${GENE_LIST_NAME:-genes_shared_final.txt}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate /storage/work/hvw5476/envs/alphagenome

python ${ROOT}/scripts/03_merge_features_and_gene_list.py --n_chunks ${N_CHUNKS} --ag_dir ${AG_DIR} \
  --out_gene_list ${FINAL}

python ${ROOT}/scripts/04_train_ctpred.py --feature_set alphagenome --feature_file ${AG} \
  --gene_list ${FINAL} --run_name ${RUN_NAME}

if ! cmp -s ${PRELIM} ${FINAL}; then
  echo "[INFO] shared gene list differs from the baseline list; re-running Enformer on ${FINAL}"
  python ${ROOT}/scripts/04_train_ctpred.py --feature_set enformer --feature_file ${ENF} \
    --gene_list ${FINAL} --run_name enformer_${RUN_NAME}
fi
