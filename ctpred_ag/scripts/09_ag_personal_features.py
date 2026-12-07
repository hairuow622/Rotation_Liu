#!/usr/bin/env python3
"""AlphaGenome features for personal haplotypes (stage 2).

Same extraction as 02_ag_tss_features.py (same tracks, central 512 bp around
the TSS), applied to every distinct haplotype of a gene within the model
window. Variants whose REF does not match the fasta are dropped and counted.

Genes are assigned to array tasks round-robin in priority order, so the
strongest eGenes finish first on every task.

Output: <outdir>/<gene>.npz with
  samples (N,), X (U, n_tracks) features of the U distinct haplotypes,
  hap_index (2N,) row of X for each haplotype (rows 2i, 2i+1 = sample i),
  n_variants, n_ref_mismatch
"""

import argparse
import importlib.util
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import jax
import jax.numpy as jnp
import kagglehub
import numpy as np
import pandas as pd
from alphagenome.data import genome
from alphagenome_research.model import dna_model as agm

spec = importlib.util.spec_from_file_location("ag_tss", Path(__file__).with_name("02_ag_tss_features.py"))
ag_tss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ag_tss)
HEADS, SEQ_LEN, HUMAN = ag_tss.HEADS, ag_tss.SEQ_LEN, ag_tss.HUMAN


def make_batch_center_fn(apply_fn, window_bp):
    half_1bp = window_bp // 2
    half_128 = max(window_bp // 128 // 2, 1)

    @jax.jit
    def center_features(params, state, seq, organism_index):
        preds = apply_fn(params, state, seq, organism_index)
        out = {}
        for head, res, _ in HEADS:
            x = preds.get(head, {}).get(res)
            if x is None:
                continue
            c = x.shape[1] // 2
            h = half_1bp if res == "predictions_1bp" else half_128
            out[head] = jnp.mean(x[:, c - h:c + h].astype(jnp.float32), axis=1)
        return out

    return center_features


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


def haplotype_sequences(ref_seq, start0, hap, seq_len):
    """Return distinct haplotype sequences in the window, their index per haplotype, and QC counts."""
    pos0 = hap["pos"] - 1 - start0
    inwin = (pos0 >= 0) & (pos0 < seq_len)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genes", default="/storage/work/hvw5476/rotation/ctpred_ag/gene_lists/stage2_egenes104.tsv")
    p.add_argument("--hapdir", default="/storage/work/hvw5476/rotation/ctpred_ag/genotype/haplotypes")
    p.add_argument("--fasta", default="/storage/work/hvw5476/rotation/data/ref/GRCh38.p13.genome.fa")
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/features/personal_ag100kb")
    p.add_argument("--sequence_length", default="100KB", choices=list(SEQ_LEN))
    p.add_argument("--window_bp", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--n_tasks", type=int, default=1)
    p.add_argument("--task_index", type=int, default=1, help="1-based")
    p.add_argument("--max_genes", type=int, default=0)
    p.add_argument("--queue", action="store_true",
                   help="ignore task split; take any unclaimed gene in priority order (lock files)")
    p.add_argument("--skip_task", default="", help="with --queue: 'i/n' genes owned by task i of an n-task array")
    args = p.parse_args()

    print("[INFO] JAX devices:", jax.devices())
    if jax.default_backend() != "gpu":
        raise RuntimeError("JAX is not using a GPU.")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    genes = select_genes(args)
    if args.max_genes:
        genes = genes.head(args.max_genes)
    print(f"[INFO] task {args.task_index}/{args.n_tasks}: {len(genes)} genes")

    ckpt = kagglehub.model_download("google/alphagenome/jax/all_folds")
    model = agm.create(ckpt, organism_settings={HUMAN: agm.OrganismSettings(fasta_path=args.fasta)})
    _, apply_fn, _ = agm.create_model(model._metadata)
    center_fn = make_batch_center_fn(apply_fn, args.window_bp)
    tracks, masks = ag_tss.track_table(model)
    head_order = [h for h, _, _ in HEADS if h in masks]
    fasta = model._get_fasta_extractor(HUMAN)
    seq_len = SEQ_LEN[args.sequence_length]
    bs = args.batch_size
    org_idx = jax.device_put(np.zeros((bs,), np.int32))

    for g in genes.itertuples():
        path = out / f"{g.gene_name}.npz"
        if path.exists() or not claim(path, args.queue):
            continue
        t0 = time.time()
        hap = dict(np.load(Path(args.hapdir) / f"{g.gene_name}.npz"))
        start0 = int(g.tss) - 1 - seq_len // 2
        ref_seq = fasta.extract(genome.Interval(chromosome=g.chrom, start=start0, end=start0 + seq_len))
        seqs, inv, n_var, n_mis = haplotype_sequences(ref_seq, start0, hap, seq_len)
        feats = []
        for b in range(0, len(seqs), bs):
            chunk = seqs[b:b + bs]
            onehot = np.stack([np.asarray(model._one_hot_encoder.encode(s)) for s in chunk])
            if len(chunk) < bs:
                onehot = np.concatenate([onehot, np.repeat(onehot[:1], bs - len(chunk), 0)])
            o = jax.device_get(center_fn(model._params, model._state, jax.device_put(onehot), org_idx))
            x = np.concatenate([np.asarray(o[h])[:, masks[h]] for h in head_order], axis=1)
            feats.append(x[:len(chunk)])
        X = np.vstack(feats).astype(np.float32)
        save_and_release(path, args.queue, samples=hap["samples"], X=X, hap_index=inv, n_variants=n_var,
                         n_ref_mismatch=n_mis)
        dt = time.time() - t0
        print(f"[INFO] {g.gene_name} (priority {g.priority}): {n_var} SNVs ({n_mis} REF mismatches), "
              f"{len(seqs)} distinct haplotypes, {dt:.0f}s ({dt / len(seqs):.3f} s/seq)", flush=True)
    print("[DONE]")


if __name__ == "__main__":
    main()
