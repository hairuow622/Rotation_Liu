#!/usr/bin/env python3
"""Extract AlphaGenome reference-genome features at each gene TSS.

Mirrors the Enformer features used by ctPred: the reference sequence is
centered on the TSS (forward strand, as in the Enformer pipeline), and each
track is averaged over the central 512 bp (Enformer: mean of central four
128-bp bins). 1-bp tracks use the central 512 positions; 128-bp tracks
(ChIP) use the central four bins.

Every human 1D track type is kept (ATAC, CAGE, DNASE, RNA_SEQ, PROCAP,
CHIP_HISTONE, CHIP_TF). Splicing outputs and contact maps are excluded
because they are not TSS-level signals.

Outputs (per chunk):
  <outdir>/chunks/ag_tss.chunk<i>of<n>.npz   genes (str) + X (genes x tracks, float32)
  <outdir>/ag_tracks.tsv                     feature column metadata (written by chunk 1)
"""

import argparse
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
from alphagenome.models import dna_output
from alphagenome_research.model import dna_model as agm

HUMAN = agm.Organism.HOMO_SAPIENS
OT = dna_output.OutputType
HEADS = [
    ("atac", "predictions_1bp", OT.ATAC),
    ("cage", "predictions_1bp", OT.CAGE),
    ("dnase", "predictions_1bp", OT.DNASE),
    ("rna_seq", "predictions_1bp", OT.RNA_SEQ),
    ("procap", "predictions_1bp", OT.PROCAP),
    ("chip_histone", "predictions_128bp", OT.CHIP_HISTONE),
    ("chip_tf", "predictions_128bp", OT.CHIP_TF),
]
SEQ_LEN = {"1MB": 2**20, "500KB": 2**19, "100KB": 2**17}


def make_center_fn(apply_fn, window_bp):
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
            x = x[0]
            c = x.shape[0] // 2
            h = half_1bp if res == "predictions_1bp" else half_128
            out[head] = jnp.mean(x[c - h:c + h].astype(jnp.float32), axis=0)
        return out

    return center_features


def track_table(model):
    md = model._metadata[HUMAN]
    out_md = model._output_metadata_by_organism[HUMAN]
    rows, masks = [], {}
    for head, _, ot in HEADS:
        df = out_md.get(ot)
        if df is None:
            continue
        masks[head] = ~np.asarray(md.padding[ot])
        df = df.reset_index(drop=True).copy()
        df.insert(0, "output_type", ot.name)
        rows.append(df)
    tracks = pd.concat(rows, ignore_index=True)
    strands = tracks["strand"] if "strand" in tracks.columns else ["."] * len(tracks)
    tracks.insert(0, "feature", [f"{t}|{n}|{s}" for t, n, s in
                                 zip(tracks["output_type"], tracks["name"], strands)])
    return tracks, masks


def load_genes(tss_path, fasta_chroms):
    tss = pd.read_csv(tss_path, index_col=0)
    tss = tss.dropna(subset=["external_gene_name"]).drop_duplicates("external_gene_name")
    tss["chrom"] = tss["TSS_enformer_input"].str.split("_").str[0]
    tss = tss[tss["chrom"].isin(fasta_chroms)]
    return tss[["external_gene_name", "chrom", "transcription_start_site"]].rename(
        columns={"external_gene_name": "gene_name", "transcription_start_site": "tss"}
    ).reset_index(drop=True)


def save_chunk(path, genes, feats):
    np.savez(path, genes=np.asarray(genes, dtype=str),
             X=np.vstack(feats).astype(np.float32) if feats else np.zeros((0, 0), np.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tss", default="/storage/work/hvw5476/rotation/data/scprediXcan_ref/coding_gene_biomart_TSS_dictionary.csv")
    p.add_argument("--fasta", default="/storage/work/hvw5476/rotation/data/ref/GRCh38.p13.genome.fa")
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/features/alphagenome")
    p.add_argument("--sequence_length", default="1MB", choices=list(SEQ_LEN))
    p.add_argument("--window_bp", type=int, default=512)
    p.add_argument("--n_chunks", type=int, default=1)
    p.add_argument("--chunk_index", type=int, default=1, help="1-based")
    p.add_argument("--max_genes", type=int, default=0, help="debug: only first N genes of the chunk")
    p.add_argument("--checkpoint_every", type=int, default=200)
    args = p.parse_args()

    print("[INFO] JAX devices:", jax.devices())
    if jax.default_backend() != "gpu":
        raise RuntimeError("JAX is not using a GPU.")

    outdir = Path(args.outdir)
    (outdir / "chunks").mkdir(parents=True, exist_ok=True)
    tag = f"chunk{args.chunk_index}of{args.n_chunks}"
    out_path = outdir / "chunks" / f"ag_tss.{tag}.npz"
    partial_path = outdir / "chunks" / f"ag_tss.{tag}.partial.npz"
    if out_path.exists():
        print(f"[INFO] {out_path} exists; nothing to do.")
        return

    ckpt = kagglehub.model_download("google/alphagenome/jax/all_folds")
    settings = {HUMAN: agm.OrganismSettings(fasta_path=args.fasta)}
    model = agm.create(ckpt, organism_settings=settings)
    _, apply_fn, _ = agm.create_model(model._metadata)
    center_fn = make_center_fn(apply_fn, args.window_bp)

    tracks, masks = track_table(model)
    if args.chunk_index == 1:
        tracks.to_csv(outdir / "ag_tracks.tsv", sep="\t", index=False)
    print(f"[INFO] {len(tracks)} tracks:", tracks["output_type"].value_counts().to_dict())

    fasta = model._get_fasta_extractor(HUMAN)
    genes = load_genes(args.tss, set(fasta._faidx.index.keys()))
    chunk = np.array_split(np.arange(len(genes)), args.n_chunks)[args.chunk_index - 1]
    genes = genes.iloc[chunk].reset_index(drop=True)
    if args.max_genes:
        genes = genes.head(args.max_genes)
    print(f"[INFO] {tag}: {len(genes)} genes")

    done_genes, feats = [], []
    if partial_path.exists():
        z = np.load(partial_path)
        done_genes, feats = list(z["genes"]), list(z["X"])
        print(f"[INFO] resuming from {len(done_genes)} genes")
    done = set(done_genes)

    seq_len = SEQ_LEN[args.sequence_length]
    org_idx = jax.device_put(np.zeros((1,), np.int32))
    head_order = [h for h, _, _ in HEADS if h in masks]
    failed = []
    t0 = time.time()
    for i, row in genes.iterrows():
        if row.gene_name in done:
            continue
        start = int(row.tss) - 1 - seq_len // 2
        interval = genome.Interval(chromosome=row.chrom, start=start, end=start + seq_len)
        try:
            seq = fasta.extract(interval)
            onehot = jax.device_put(np.asarray(model._one_hot_encoder.encode(seq))[np.newaxis])
            out = jax.device_get(center_fn(model._params, model._state, onehot, org_idx))
            feats.append(np.concatenate([np.asarray(out[h])[masks[h]] for h in head_order]))
            done_genes.append(row.gene_name)
        except Exception as e:
            print(f"[ERROR] {row.gene_name}: {e}")
            failed.append({"gene_name": row.gene_name, "error": str(e)})

        n = len(done_genes)
        if n % 25 == 0:
            rate = (time.time() - t0) / max(i + 1, 1)
            print(f"[INFO] {n}/{len(genes)} genes, {rate:.2f} s/gene", flush=True)
        if args.checkpoint_every and n % args.checkpoint_every == 0:
            save_chunk(partial_path, done_genes, feats)

    save_chunk(out_path, done_genes, feats)
    if partial_path.exists():
        partial_path.unlink()
    if failed:
        pd.DataFrame(failed).to_csv(outdir / "chunks" / f"ag_tss.{tag}.failed.tsv", sep="\t", index=False)
    print(f"[DONE] {out_path}: {len(done_genes)} genes x {feats[0].shape[0] if feats else 0} tracks; "
          f"{len(failed)} failed; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
