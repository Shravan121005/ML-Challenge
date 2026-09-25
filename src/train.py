"""Train the pair classifier and tune the assignment threshold.

Validation protocol (no leakage): Source-1 entities are split 80/20. Training
rows only involve train-fold S1 entities (as candidate AND as true match).
The model then scores *every* train query exactly like the test run, each
query is assigned to its best S1 (if prob >= t), and macro F0.5 is computed
over the held-out 20% S1 entities. The final model is refit on all folds.

Usage:  python src/train.py [--skip-block]
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

import pipeline
from config import MODELS, N_JOBS, WORK
from evaluation import macro_f05

TRAIN_PARTS_PER_SOURCE = 4
QUERY_FRAC = 0.4
VAL_FRAC = 0.2
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
              device="cuda" if xgb.build_info().get("USE_CUDA") else "cpu",
              max_depth=8, eta=0.08, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=5, nthread=N_JOBS, seed=42)
MAX_ROUNDS = 800


def dump(val_mask):
    parts = [(p, s) for s in (2, 3)
             for p in [q for q, qs in pipeline.query_parts("train") if qs == s][:TRAIN_PARTS_PER_SOURCE]]
    dfs = Parallel(n_jobs=N_JOBS)(delayed(pipeline.dump_part)("train", p, s, QUERY_FRAC, val_mask, i)
                                  for i, (p, s) in enumerate(parts))
    df = pd.concat([d for d in dfs if d is not None], ignore_index=True)
    print(f"[train] rows {len(df):,}, positives {int(df.label.sum()):,}", flush=True)
    return df


def fit(df, rounds=None):
    X, y = df.drop(columns=["label"]), df["label"].to_numpy()
    if rounds is None:
        rng = np.random.default_rng(0)
        tr = rng.random(len(df)) < 0.9
        dtr = xgb.QuantileDMatrix(X[tr], y[tr])
        dva = xgb.DMatrix(X[~tr], y[~tr])
        bst = xgb.train(PARAMS, dtr, MAX_ROUNDS, evals=[(dva, "val")],
                        early_stopping_rounds=40, verbose_eval=100)
        return bst, bst.best_iteration + 1
    return xgb.train(PARAMS, xgb.QuantileDMatrix(X, y), rounds), rounds


def validate(model_path, val_mask):
    pipeline.stage_score("train", model_path)
    best = pipeline.best_per_query("train")
    true = np.concatenate([np.load(p.replace(".parquet", "_true.npy")) for p, *_ in best])
    n1 = len(val_mask)
    res = {}
    for t in np.round(np.arange(0.2, 0.96, 0.05), 2):
        pred = np.concatenate([a for _, a in pipeline.assign(best, t)])
        res[float(t)] = macro_f05(pred, true, n1, val_mask)
    t_best = max(res, key=res.get)
    print("[validate] F0.5 by threshold:", {k: round(v, 4) for k, v in res.items()})
    # Upper bound: perfect decisions on our candidate set
    cand_hit = np.zeros_like(true, dtype=bool)
    off = 0
    for p, *_ in best:
        z = np.load(p.replace(".parquet", "_cand.npz"))
        tr = np.load(p.replace(".parquet", "_true.npy"))
        h = z["s1"] == tr[z["q"]]
        cand_hit[off + z["q"][h]] = True
        off += len(tr)
    oracle = np.where(cand_hit, true, -1)
    print(f"[validate] best threshold {t_best}: F0.5 = {res[t_best]:.4f}  "
          f"(blocking ceiling {macro_f05(oracle, true, n1, val_mask):.4f})", flush=True)
    return t_best, res[t_best]


def main():
    t0 = time.time()
    if "--skip-block" not in sys.argv:
        pipeline.stage_block("train")
    os.makedirs(MODELS, exist_ok=True)
    n1 = len(np.load(os.path.join(WORK, "train", "s1_nmatch.npy")))
    val_mask = np.random.default_rng(123).random(n1) < VAL_FRAC

    df = dump(val_mask)
    bst, rounds = fit(df)
    del df
    val_path = os.path.join(MODELS, "xgb_val.json")
    bst.save_model(val_path)
    imp = pd.Series(bst.get_score(importance_type="gain")).sort_values(ascending=False)
    print("[train] top features by gain:\n", imp.head(15).round(1).to_string(), flush=True)

    threshold, f = validate(val_path, val_mask)

    print("[train] refitting on all folds ...", flush=True)
    df = dump(np.zeros(n1, dtype=bool))
    bst, _ = fit(df, rounds)
    bst.save_model(os.path.join(MODELS, "xgb_final.json"))
    with open(os.path.join(MODELS, "config.json"), "w") as fh:
        json.dump({"threshold": threshold, "val_f05": f, "rounds": rounds}, fh, indent=2)
    with open(os.path.join(MODELS, "xgb_model.pkl"), "wb") as fh:      # pickle copy of the final model
        pickle.dump({"model": bst, "features": bst.feature_names, "threshold": threshold,
                     "val_f05": f, "rounds": rounds}, fh)
    print(f"[train] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
