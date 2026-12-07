#!/usr/bin/env python3
"""Find the Enformer window/bin convention that reproduces Gene_epigenomics_v0.csv.

Runs the reference sequence of a few genes with the window shifted by a few
offsets and saves bins 440-455 of the human head, for comparison offline.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyfaidx
import tensorflow as tf
import tensorflow_hub as hub

spec = importlib.util.spec_from_file_location("enf", Path(__file__).with_name("10_enformer_personal_features.py"))
enf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enf)

SHIFTS = [-128, -64, -2, -1, 0, 1, 2, 64, 128]
genes = pd.read_csv("/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv", sep="\t").head(10)
model = hub.load(enf.MODEL_URL).model
fa = pyfaidx.Fasta("/storage/work/hvw5476/rotation/data/ref/GRCh38.p13.genome.fa")
out = {}
for g in genes.itertuples():
    xs = np.stack([enf.one_hot(enf.fetch(fa, g.chrom, int(g.tss) - 1 - enf.SEQ_LEN // 2 + s)) for s in SHIFTS])
    y = np.concatenate([model.predict_on_batch(tf.constant(xs[i:i + 3]))["human"].numpy() for i in range(0, len(xs), 3)])
    out[g.gene_name] = y[:, 440:456, :]
    print(g.gene_name, flush=True)
np.savez("/storage/work/hvw5476/rotation/ctpred_ag/features/personal_enformer/offset_check.npz",
         genes=np.asarray(list(out)), shifts=np.asarray(SHIFTS), Y=np.stack(list(out.values())))
print("[DONE]")
