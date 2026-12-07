#!/bin/bash
cd /storage/work/hvw5476/rotation/ctpred_ag
P=/storage/work/hvw5476/envs/alphagenome/bin/python
$P -c "
import numpy as np, glob
for d in ['features/personal_ag100kb','features/personal_enformer']:
    fs=[f for f in glob.glob(d+'/*.npz') if 'reference' not in f and 'offset' not in f]
    bad=0; nfeat=set(); u=[]
    for f in fs:
        z=np.load(f); bad+= (len(z['hap_index'])!=516) or (z['hap_index'].max()>=len(z['X'])) or (not np.isfinite(z['X']).all())
        nfeat.add(z['X'].shape[1]); u.append(len(z['X']))
    print(d, len(fs), 'bad', bad, 'n_features', nfeat, 'distinct haplotypes total', sum(u))
"
$P scripts/11_predict_personal.py --featdir features/personal_ag100kb --modeldir results/alphagenome_100kb_saved/models --run ag100kb
$P scripts/11_predict_personal.py --featdir features/personal_enformer --modeldir results/enformer_saved/models --run enformer
$P scripts/11_predict_personal.py --featdir features/personal_ag100kb --modeldir results/alphagenome_100kb_saved/models --run ag100kb --hap_mode predict_then_average
$P scripts/11_predict_personal.py --featdir features/personal_enformer --modeldir results/enformer_saved/models --run enformer --hap_mode predict_then_average
$P scripts/13_eval_cross_individual.py
$P scripts/14_plot_cross_individual.py
