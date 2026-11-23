#!/usr/bin/env python3
"""Train ctPred on Enformer or AlphaGenome TSS features with a fixed grid search.

The model, loss, output activation, 100 epochs with best-validation-loss
checkpointing, and chromosome split follow scPrediXcan ctPred_utils.py /
ctPred_train.json. Note: the original ctPred reuses ONE hidden Linear module
for all hidden layers (shared weights); this is kept for a faithful baseline.

The same hyperparameter grid is used for every feature set. The configuration
with the best validation Pearson r is refit with several seeds and evaluated
on the test chromosomes.

Outputs under <outdir>/<feature_set>/:
  grid_<celltype>.tsv            every grid config: val/test metrics
  test_pred_<celltype>.tsv       per-gene test predictions (selected config, seed-averaged)
  summary.tsv                    one row per cell type
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SPLIT_JSON = "/storage/work/hvw5476/rotation/scPrediXcan/Scripts/ctPred/ctPred_train.json"

GRID = {
    "preprocess": ["raw", "log1p_z"],
    "learning_rate": [9e-5, 3e-4, 1e-3],
    "hidden_dim": [64, 256],
    "dropout_rate": [0.05, 0.2],
}
FIXED = {"num_layers": 4, "reg_lambda": 5e-4, "epochs": 100, "batch_size": 1000}
ORIGINAL = {"preprocess": "raw", "learning_rate": 9e-5, "hidden_dim": 64, "dropout_rate": 0.05}


class CtPred(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout_rate):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout_rate)]
        hidden_layer = [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout_rate)]
        for _ in range(num_layers - 1):
            layers.extend(hidden_layer)
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.net(x))
        return x / (1 + F.softplus(x - 1))


def load_features(feature_set, path):
    if feature_set == "enformer":
        df = pd.read_csv(path, index_col=0)
        df = df.drop_duplicates("gene_name").set_index("gene_name").drop(columns=["chromo"])
        return df.index.to_numpy(), df.to_numpy(np.float32)
    z = np.load(path, allow_pickle=False)
    return z["genes"], z["X"].astype(np.float32)


def preprocess(X, train_idx, mode):
    if mode == "raw":
        return X
    X = np.log1p(np.clip(X, 0, None))
    mu = X[train_idx].mean(0)
    sd = X[train_idx].std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def metrics(y, p):
    if np.ptp(p) == 0:
        return {"pearson": np.nan, "spearman": np.nan}
    return {"pearson": float(pearsonr(y, p)[0]), "spearman": float(spearmanr(y, p)[0])}


def train_one(Xtr, ytr, Xva, yva, Xte, cfg, seed):
    torch.manual_seed(seed)
    model = CtPred(Xtr.shape[1], cfg["hidden_dim"], FIXED["num_layers"], cfg["dropout_rate"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=FIXED["reg_lambda"])
    n = Xtr.shape[0]
    best_loss, best_state = float("inf"), None
    for _ in range(FIXED["epochs"]):
        model.eval()
        with torch.no_grad():
            val_loss = F.mse_loss(model(Xva).reshape(-1), yva).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for b in range(0, n, FIXED["batch_size"]):
            idx = perm[b:b + FIXED["batch_size"]]
            opt.zero_grad()
            loss = F.mse_loss(model(Xtr[idx]).reshape(-1), ytr[idx])
            loss.backward()
            opt.step()
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(Xva).reshape(-1).cpu().numpy(), model(Xte).reshape(-1).cpu().numpy()


def run_celltype(ct, genes, X_all, targets_dir, gene_list, split, outdir, n_seeds):
    tgt = pd.read_csv(Path(targets_dir) / f"{ct}.csv").drop_duplicates("gene_name").set_index("gene_name")
    pos = pd.Series(np.arange(len(genes)), index=genes)
    use = [g for g in gene_list if g in tgt.index and g in pos.index]
    chromo = tgt.loc[use, "chromo"].to_numpy()
    y = tgt.loc[use, "mean_expression"].to_numpy(np.float32)
    X = X_all[pos.loc[use].to_numpy()]
    tr = np.isin(chromo, split["training_set"])
    va = np.isin(chromo, split["valid_set"])
    te = np.isin(chromo, split["test_set"])
    tr_idx = np.where(tr)[0]

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    cache = {}
    rows = []
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        cfg = dict(zip(keys, values))
        if cfg["preprocess"] not in cache:
            Xp = preprocess(X, tr_idx, cfg["preprocess"])
            cache[cfg["preprocess"]] = (to_t(Xp[tr]), to_t(Xp[va]), to_t(Xp[te]))
        Xtr, Xva, Xte = cache[cfg["preprocess"]]
        pva, pte = train_one(Xtr, to_t(y[tr]), Xva, to_t(y[va]), Xte, cfg, seed=1024)
        mva, mte = metrics(y[va], pva), metrics(y[te], pte)
        rows.append({**cfg, "is_original_config": cfg == ORIGINAL,
                     "val_pearson": mva["pearson"], "val_spearman": mva["spearman"],
                     "test_pearson": mte["pearson"], "test_spearman": mte["spearman"]})
    grid = pd.DataFrame(rows).sort_values("val_pearson", ascending=False)
    grid.to_csv(outdir / f"grid_{ct}.tsv", sep="\t", index=False)

    best = grid.iloc[0][keys].to_dict()
    best["hidden_dim"] = int(best["hidden_dim"])
    Xtr, Xva, Xte = cache[best["preprocess"]]
    preds = []
    for s in range(n_seeds):
        _, pte = train_one(Xtr, to_t(y[tr]), Xva, to_t(y[va]), Xte, best, seed=1024 + s)
        preds.append(pte)
    # A seed can collapse to a constant output (dead ReLU); exclude it and report the count.
    seed_metrics = [metrics(y[te], p) for p in preds]
    ok = [i for i, m in enumerate(seed_metrics) if np.isfinite(m["pearson"])]
    seed_metrics = [seed_metrics[i] for i in ok]
    mean_pred = np.mean([preds[i] for i in ok], axis=0) if ok else np.mean(preds, axis=0)
    pd.DataFrame({"gene_name": np.asarray(use)[te], "chromo": chromo[te], "observed": y[te],
                  "predicted": mean_pred}).to_csv(outdir / f"test_pred_{ct}.tsv", sep="\t", index=False)

    orig = grid[grid["is_original_config"]].iloc[0]
    return {"celltype": ct, "n_genes": len(use), "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "n_test": int(te.sum()), "n_features": X.shape[1],
            **{f"best_{k}": v for k, v in best.items()},
            "n_seeds_ok": len(ok), "n_seeds": n_seeds,
            "test_pearson_seedmean": float(np.mean([m["pearson"] for m in seed_metrics])),
            "test_pearson_seedsd": float(np.std([m["pearson"] for m in seed_metrics])),
            "test_spearman_seedmean": float(np.mean([m["spearman"] for m in seed_metrics])),
            "test_spearman_seedsd": float(np.std([m["spearman"] for m in seed_metrics])),
            "test_pearson_ensemble": metrics(y[te], mean_pred)["pearson"],
            "test_spearman_ensemble": metrics(y[te], mean_pred)["spearman"],
            "original_config_test_pearson": orig["test_pearson"],
            "original_config_test_spearman": orig["test_spearman"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_set", required=True, choices=["enformer", "alphagenome"])
    p.add_argument("--feature_file", required=True)
    p.add_argument("--gene_list", required=True, help="one gene_name per line; shared by both feature sets")
    p.add_argument("--targets_dir", default="/storage/work/hvw5476/rotation/ctpred_ag/targets")
    p.add_argument("--celltypes", nargs="*", default=None)
    p.add_argument("--outdir", default="/storage/work/hvw5476/rotation/ctpred_ag/results")
    p.add_argument("--run_name", default=None, help="subfolder name; default = feature_set")
    p.add_argument("--n_seeds", type=int, default=5)
    args = p.parse_args()

    print("[INFO] device:", DEVICE)
    split = json.load(open(SPLIT_JSON))
    outdir = Path(args.outdir) / (args.run_name or args.feature_set)
    outdir.mkdir(parents=True, exist_ok=True)
    gene_list = [g.strip() for g in open(args.gene_list) if g.strip()]

    t0 = time.time()
    genes, X = load_features(args.feature_set, args.feature_file)
    print(f"[INFO] features: {X.shape} loaded in {time.time() - t0:.0f}s; gene list: {len(gene_list)}")

    cts = args.celltypes or sorted(f.stem for f in Path(args.targets_dir).glob("*.csv"))
    summary = []
    for ct in cts:
        t1 = time.time()
        res = run_celltype(ct, genes, X, args.targets_dir, gene_list, split, outdir, args.n_seeds)
        summary.append(res)
        print(f"[DONE] {ct}: test pearson {res['test_pearson_seedmean']:.3f} "
              f"({res['n_seeds_ok']}/{res['n_seeds']} seeds ok) "
              f"spearman {res['test_spearman_seedmean']:.3f} "
              f"(original cfg pearson {res['original_config_test_pearson']:.3f}) "
              f"{(time.time() - t1) / 60:.1f} min", flush=True)
        pd.DataFrame(summary).to_csv(outdir / "summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
