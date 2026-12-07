#!/usr/bin/env python3
"""Predict per-individual expression from personal features with saved ctPred models.

Main: average the two haplotypes' features per individual, apply the stage-1
preprocessing (train-set log1p_z statistics), predict with every saved seed
and average the seeds.
Sensitivity (--hap_mode predict_then_average): predict each haplotype, then
average the two predictions.

Output: <outdir>/<run>/pred_<celltype>[_hapavg].tsv  genes x individuals
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

spec = importlib.util.spec_from_file_location("train", Path(__file__).with_name("04_train_ctpred.py"))
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)

CELLTYPES = ["B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"]


def load_models(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    models = []
    for state in ck["states"]:
        m = train.CtPred(ck["input_dim"], cfg["hidden_dim"], ck["fixed"]["num_layers"], cfg["dropout_rate"])
        m.load_state_dict(state)
        models.append(m.eval())
    return cfg["preprocess"], ck["preprocess_stats"], models


def transform(X, mode, stats):
    if mode == "raw":
        return X
    return (np.log1p(np.clip(X, 0, None)) - stats["mu"]) / stats["sd"]


def predict(models, X):
    with torch.no_grad():
        t = torch.tensor(X, dtype=torch.float32)
        return np.mean([m(t).reshape(-1).numpy() for m in models], axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--featdir", required=True, help="per-gene npz from 09 or 10")
    p.add_argument("--modeldir", required=True, help="results/<run>_saved/models")
    p.add_argument("--run", required=True)
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/results/personal")
    p.add_argument("--hap_mode", default="average_features", choices=["average_features", "predict_then_average"])
    args = p.parse_args()

    out = Path(args.outdir) / args.run
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.featdir).glob("*.npz"))
    files = [f for f in files if "." not in f.stem and not f.stem.startswith(("reference", "offset_check"))]
    print(f"[INFO] {len(files)} genes with features")
    data = {f.stem: dict(np.load(f)) for f in files}
    samples = next(iter(data.values()))["samples"]

    for ct in CELLTYPES:
        mode, stats, models = load_models(Path(args.modeldir) / f"{ct}.pt")
        rows = {}
        for g, d in data.items():
            assert (d["samples"] == samples).all()
            idx = d["hap_index"].reshape(-1, 2)
            if args.hap_mode == "average_features":
                Xi = (d["X"][idx[:, 0]] + d["X"][idx[:, 1]]) / 2
                rows[g] = predict(models, transform(Xi, mode, stats))
            else:
                ph = predict(models, transform(d["X"], mode, stats))
                rows[g] = (ph[idx[:, 0]] + ph[idx[:, 1]]) / 2
        suffix = "" if args.hap_mode == "average_features" else "_hapavg"
        pd.DataFrame(rows, index=samples).T.to_csv(out / f"pred_{ct}{suffix}.tsv", sep="\t", float_format="%.6g")
        print(f"[INFO] {ct}: {len(rows)} genes, {len(models)} seeds", flush=True)


if __name__ == "__main__":
    main()
