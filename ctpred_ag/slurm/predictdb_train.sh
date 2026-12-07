#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%A_%a.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%A_%a.err
#SBATCH --job-name=pdb_train
#SBATCH --time=12:00:00
#SBATCH --mem=100G
#SBATCH --cpus-per-task=24
#SBATCH --account=dxl46_sc_default
#SBATCH --partition=sla-prio

# l-ctPred: one PredictDb-nextflow run per (sequence model, cell type).
# Array index 1-22: 1-11 = enformer, 12-22 = ag100kb, cell types in CELLTYPES order.
#   sbatch --array=1-22 slurm/predictdb_train.sh        (all)
#   sbatch --array=17 slurm/predictdb_train.sh          (ag100kb T4 only)
set -euo pipefail
CELLTYPES=(B NK PB Progen Prolif T4 T8 cDC cM ncM pDC)
RUNS=(enformer ag100kb)
i=$((SLURM_ARRAY_TASK_ID - 1))
RUN=${RUNS[$((i / 11))]}
CT=${CELLTYPES[$((i % 11))]}
NAME=${RUN}_${CT}

ROOT=/storage/work/hvw5476/rotation/ctpred_ag/predictdb
IN=$ROOT/inputs
export PATH=/storage/work/hvw5476/envs/predictdb/bin:$PATH
export NXF_HOME=$ROOT/.nextflow_home
export NXF_OPTS="-Xms1g -Xmx4g"
export NXF_SYNTAX_PARSER=v1   # pipeline config uses functions, which the strict (v2) parser rejects
mkdir -p $ROOT/runs/$NAME && cd $ROOT/runs/$NAME
echo "[INFO] $NAME on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs"

nextflow -log $ROOT/runs/$NAME/nextflow.log run $ROOT/PredictDb-nextflow/main.nf \
  -c $ROOT/local.config \
  -work-dir $ROOT/runs/$NAME/work \
  --gene_annotation $IN/gene_annot.txt \
  --snp_annotation $IN/snp_annot.txt \
  --genotype $IN/genotype.txt \
  --gene_exp $IN/expr/$NAME.txt \
  --prefix $NAME \
  --outdir $ROOT/results/$NAME \
  -resume
ls -la $ROOT/results/$NAME
