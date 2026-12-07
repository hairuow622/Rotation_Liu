#!/bin/bash
#SBATCH --output=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.out
#SBATCH --error=/storage/work/hvw5476/rotation/ctpred_ag/logs/%x_%j.err
#SBATCH --job-name=stage2_post_test
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --account=dxl46_sc_default
#SBATCH --partition=sla-prio

# Stage-2 evaluation on all 2,385 test-chromosome genes. Same steps as
# stage2_post.sh, but everything is written to results/personal_test so the
# 104-eGene results in results/personal stay untouched.
set -euo pipefail
cd /storage/work/hvw5476/rotation/ctpred_ag
P=/storage/work/hvw5476/envs/alphagenome/bin/python
RES=results/personal_test
GENES=gene_lists/stage2_test_genes_eval.tsv   # test genes + eGene annotations (maxz_*, batch) for the 104

$P -c "
import numpy as np, glob
for d in ['features/personal_ag100kb','features/personal_enformer']:
    fs=[f for f in glob.glob(d+'/*.npz') if 'reference' not in f and 'offset' not in f]
    bad=0; nfeat=set(); u=[]
    for f in fs:
        z=np.load(f); bad+= (len(z['hap_index'])!=516) or (z['hap_index'].max()>=len(z['X'])) or (not np.isfinite(z['X']).all())
        nfeat.add(z['X'].shape[1]); u.append(len(z['X']))
    print(d, len(fs), 'bad', bad, 'n_features', nfeat, 'distinct haplotypes total', sum(u), flush=True)
"
$P scripts/12_prepare_observed.py --genes $GENES --outdir $RES/observed
$P scripts/11_predict_personal.py --featdir features/personal_ag100kb --modeldir results/alphagenome_100kb_saved/models --run ag100kb --outdir $RES
$P scripts/11_predict_personal.py --featdir features/personal_enformer --modeldir results/enformer_saved/models --run enformer --outdir $RES
$P scripts/11_predict_personal.py --featdir features/personal_ag100kb --modeldir results/alphagenome_100kb_saved/models --run ag100kb --hap_mode predict_then_average --outdir $RES
$P scripts/11_predict_personal.py --featdir features/personal_enformer --modeldir results/enformer_saved/models --run enformer --hap_mode predict_then_average --outdir $RES
$P scripts/13_eval_cross_individual.py --resdir $RES --genes $GENES
$P scripts/14_plot_cross_individual.py --resdir $RES --out figures/stage2_test_cross_individual.png
