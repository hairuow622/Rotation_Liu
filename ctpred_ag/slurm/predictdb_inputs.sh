#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.err
#SBATCH --job-name=pdb_inputs
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --account=dxl46_sc_default
#SBATCH --partition=sla-prio
set -euo pipefail
cd /storage/work/hvw5476/rotation/ctpred_ag
/storage/work/hvw5476/envs/alphagenome/bin/python scripts/15_predictdb_inputs.py
