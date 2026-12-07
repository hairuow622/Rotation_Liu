#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.err
#SBATCH --job-name=env_predictdb
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_sc_default
#SBATCH --partition=sla-prio

# Conda env for PredictDb-nextflow: Nextflow + Java, R with glmnet and friends.
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -p /storage/work/hvw5476/envs/predictdb -c conda-forge -c bioconda --override-channels \
  nextflow openjdk=17 r-base=4.3 r-glmnet r-dplyr r-tidyverse r-reshape2 r-optparse r-rsqlite \
  python=3.11 pandas numpy
E=/storage/work/hvw5476/envs/predictdb/bin
$E/nextflow -version
$E/Rscript -e 'for (p in c("glmnet","dplyr","tidyverse","reshape2","optparse","RSQLite")) cat(p, as.character(packageVersion(p)), "\n")'
