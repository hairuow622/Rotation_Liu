#!/usr/bin/env python3
"""Enformer features for personal haplotypes (stage 2), and a reference check.

Reproduces Gene_epigenomics_v0.csv exactly (r = 1.000 on 10 genes, see
10b_enformer_offset_check.py): a 393,216 bp sequence with 0-based start
tss - 196,608 (TF Hub model), human head output of 896 x 5313, mean of the
0-based bins 447-450.

--mode reference   reference-sequence features for the listed genes, to be
                   compared with Gene_epigenomics_v0.csv
--mode personal    distinct haplotypes per gene, same output format as
                   09_ag_personal_features.py
"""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import pyfaidx
import tensorflow as tf
import tensorflow_hub as hub

SEQ_LEN = 393_216
BINS = slice(447, 451)
MODEL_URL = "https://www.kaggle.com/models/deepmind/enformer/TensorFlow2/enformer/1"
LUT = np.zeros((256, 4), np.float32)
for i, b in enumerate(b"ACGT"):
    LUT[b] = np.eye(4, dtype=np.float32)[i]
    LUT[ord(chr(b).lower())] = np.eye(4, dtype=np.float32)[i]


def one_hot(seq):
    return LUT[np.frombuffer(seq.encode(), np.uint8)]


def select_genes(args):
    genes = pd.read_csv(args.genes, sep="\t").sort_values("priority").reset_index(drop=True)
    if not args.queue:
        return genes.iloc[args.task_index - 1::args.n_tasks]
    if args.skip_task:
        i, n = map(int, args.skip_task.split("/"))
        genes = genes.drop(index=genes.index[i - 1::n])
    return genes


def claim(path, queue):
    """With --queue, atomically create <gene>.lock; False if another worker holds it."""
    if not queue:
        return True
    try:
        os.close(os.open(str(path.with_suffix(".lock")), os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def save_and_release(path, queue, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    if queue:
        path.with_suffix(".lock").unlink(missing_ok=True)


def haplotype_sequences(ref_seq, start0, hap):
    pos0 = hap["pos"] - 1 - start0
    inwin = (pos0 >= 0) & (pos0 < SEQ_LEN)
    pos0, ref, alt, H = pos0[inwin], hap["ref"][inwin], hap["alt"][inwin], hap["H"][:, inwin]
    ref_ok = np.array([ref_seq[i].upper() == r for i, r in zip(pos0, ref)], bool)
    pos0, alt, H = pos0[ref_ok], alt[ref_ok], H[:, ref_ok]
    if H.shape[1] == 0:
        return [ref_seq], np.zeros(H.shape[0], np.int64), 0, int((~ref_ok).sum())
    uniq, inv = np.unique(H, axis=0, return_inverse=True)
    base = np.frombuffer(ref_seq.encode(), dtype="S1").copy()
    alt_b = np.asarray(alt, dtype="S1")
    seqs = []
    for row in uniq:
        s = base.copy()
        m = row.astype(bool)
        s[pos0[m]] = alt_b[m]
        seqs.append(s.tobytes().decode())
    return seqs, inv.reshape(-1), int(H.shape[1]), int((~ref_ok).sum())


def fetch(fa, chrom, start0):
    """Reference sequence for [start0, start0 + SEQ_LEN), N-padded beyond chromosome ends."""
    clen = len(fa[chrom])
    s, e = max(start0, 0), min(start0 + SEQ_LEN, clen)
    seq = fa[chrom][s:e].seq
    return "N" * (s - start0) + seq + "N" * (start0 + SEQ_LEN - e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["reference", "personal"], required=True)
    p.add_argument("--genes", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv")
    p.add_argument("--hapdir", default="/storage/work/hvw5476/rotation/ctpred_ag/genotype/haplotypes")
    p.add_argument("--fasta", default="/storage/work/hvw5476/rotation/data/ref/GRCh38.p13.genome.fa")
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/features/personal_enformer")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--n_tasks", type=int, default=1)
    p.add_argument("--task_index", type=int, default=1)
    p.add_argument("--max_genes", type=int, default=0)
    p.add_argument("--queue", action="store_true",
                   help="ignore task split; take any unclaimed gene in priority order (lock files)")
    p.add_argument("--skip_task", default="", help="with --queue: 'i/n' genes owned by task i of an n-task array")
    args = p.parse_args()

    print("[INFO] GPUs:", tf.config.list_physical_devices("GPU"))
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("TensorFlow is not using a GPU.")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    genes = select_genes(args)
    if args.max_genes:
        genes = genes.head(args.max_genes)
    print(f"[INFO] task {args.task_index}/{args.n_tasks}: {len(genes)} genes")

    model = hub.load(MODEL_URL).model
    fa = pyfaidx.Fasta(args.fasta)
    bs = args.batch_size

    def predict(seqs):
        feats = []
        for b in range(0, len(seqs), bs):
            chunk = seqs[b:b + bs]
            x = np.stack([one_hot(s) for s in chunk])
            if len(chunk) < bs:
                x = np.concatenate([x, np.repeat(x[:1], bs - len(chunk), 0)])
            y = model.predict_on_batch(tf.constant(x))["human"].numpy()
            feats.append(y[:len(chunk), BINS, :].mean(axis=1))
        return np.vstack(feats).astype(np.float32)

    if args.mode == "reference":
        names, X = [], []
        for g in genes.itertuples():
            t0 = time.time()
            X.append(predict([fetch(fa, g.chrom, int(g.tss) - SEQ_LEN // 2)])[0])
            names.append(g.gene_name)
            print(f"[INFO] {g.gene_name}: {time.time() - t0:.1f}s", flush=True)
        np.savez(out / f"reference_task{args.task_index}.npz", genes=np.asarray(names), X=np.vstack(X))
        print("[DONE]")
        return

    for g in genes.itertuples():
        path = out / f"{g.gene_name}.npz"
        if path.exists() or not claim(path, args.queue):
            continue
        t0 = time.time()
        hap = dict(np.load(Path(args.hapdir) / f"{g.gene_name}.npz"))
        start0 = int(g.tss) - SEQ_LEN // 2
        seqs, inv, n_var, n_mis = haplotype_sequences(fetch(fa, g.chrom, start0), start0, hap)
        X = predict(seqs)
        save_and_release(path, args.queue, samples=hap["samples"], X=X, hap_index=inv, n_variants=n_var,
                         n_ref_mismatch=n_mis)
        dt = time.time() - t0
        print(f"[INFO] {g.gene_name} (priority {g.priority}): {n_var} SNVs ({n_mis} REF mismatches), "
              f"{len(seqs)} distinct haplotypes, {dt:.0f}s ({dt / len(seqs):.3f} s/seq)", flush=True)
    print("[DONE]")


if __name__ == "__main__":
    main()
