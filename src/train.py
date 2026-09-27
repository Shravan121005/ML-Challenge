"""Train the two-stage matcher with S1-grouped 5-fold cross-fitting.

  1. blocking on train (unless --skip-block)
  2. dump stage-1 training rows (sampled queries) tagged with S1 folds
  3. stage-1: one XGBoost per fold, trained without that fold's S1 entities
     (neither as candidate nor as the query's true match)
  4. score every train pair out-of-fold (its S1's fold model) -> p1
  5. stage-2 collective model, 5-fold again -> out-of-fold p2, threshold tuning
The printed F0.5 is out-of-fold over all 2.2M train Source-1 entities.

Usage:  python src/train.py [--skip-block] [--skip-stage1] [--skip-ce] [--retrain-ce]
        (environment: ER_CE=0 disables the cross-encoder, ER_CONTEXT=0 the context features)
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

import cross_encoder
import features
import pipeline
import stage2
from config import MODELS, N_JOBS, WORK, xgb_train

N_FOLDS = stage2.N_FOLDS
TRAIN_PARTS_PER_SOURCE = 7
QUERY_FRAC = 0.3
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
              device=os.environ.get("ER_XGB_DEVICE") or ("cuda" if xgb.build_info().get("USE_CUDA") else "cpu"),
              max_depth=8, eta=0.1, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=5, nthread=N_JOBS, seed=42)
MAX_ROUNDS = 1500


def stage1_paths():
    return [os.path.join(MODELS, f"stage1_f{f}.json") for f in range(N_FOLDS)]


def dump(s1_fold):
    features.ensure_name_dups("train")
    parts = [(p, s) for s in (2, 3)
             for p in [q for q, qs in pipeline.query_parts("train") if qs == s][:TRAIN_PARTS_PER_SOURCE]]
    dfs = Parallel(n_jobs=N_JOBS)(delayed(pipeline.dump_part)("train", p, s, QUERY_FRAC, s1_fold, i)
                                  for i, (p, s) in enumerate(parts))
    df = pd.concat([d for d in dfs if d is not None], ignore_index=True)
    print(f"[train] stage-1 rows {len(df):,}, positives {int(df.label.sum()):,}, "
          f"features {df.shape[1] - 3}", flush=True)
    return df


def train_stage1(df):
    feats = [c for c in df.columns if c not in ("label", "fold", "qfold")]
    y, fold, qfold = df["label"].to_numpy(), df["fold"].to_numpy(), df["qfold"].to_numpy()
    X = df[feats]
    rounds = None
    for f in range(N_FOLDS):
        tr = (fold != f) & (qfold != f)
        if rounds is None:                              # early stopping on fold 0's held-out rows
            dva = xgb.DMatrix(X[fold == f], y[fold == f])
            bst = xgb_train(PARAMS, lambda: xgb.QuantileDMatrix(X[tr], y[tr]), MAX_ROUNDS,
                            evals=[(dva, "oof")], early_stopping_rounds=50, verbose_eval=200)
            rounds = bst.best_iteration + 1
            bst = bst[:rounds]
        else:
            bst = xgb_train(PARAMS, lambda: xgb.QuantileDMatrix(X[tr], y[tr]), rounds)
        bst.save_model(stage1_paths()[f])
        print(f"[train] stage-1 fold {f} done ({rounds} rounds)", flush=True)
    imp = pd.Series(bst.get_score(importance_type="gain")).sort_values(ascending=False)
    print("[train] stage-1 top features:\n", imp.head(20).round(1).to_string(), flush=True)
    return rounds


def export_pickle(threshold, f05):
    obj = {"stage1": [], "stage2": [], "threshold": threshold, "oof_f05": f05}
    for f in range(N_FOLDS):
        for k, path in (("stage1", stage1_paths()[f]), ("stage2", os.path.join(MODELS, f"stage2_f{f}.json"))):
            b = xgb.Booster()
            b.load_model(path)
            obj[k].append(b)
    obj["stage1_features"] = obj["stage1"][0].feature_names
    obj["stage2_features"] = obj["stage2"][0].feature_names
    with open(os.path.join(MODELS, "xgb_model.pkl"), "wb") as fh:
        pickle.dump(obj, fh)


def main():
    t0 = time.time()
    if "--skip-block" not in sys.argv and "--skip-stage1" not in sys.argv:
        pipeline.stage_block("train")
    os.makedirs(MODELS, exist_ok=True)
    n1 = len(np.load(os.path.join(WORK, "train", "s1_nmatch.npy")))
    s1_fold = np.random.default_rng(123).integers(0, N_FOLDS, n1).astype(np.int8)
    np.save(os.path.join(WORK, "train", "s1_fold.npy"), s1_fold)

    if "--skip-stage1" not in sys.argv:
        df = dump(s1_fold)
        rounds = train_stage1(df)
        del df
        pipeline.stage_score("train", stage1_paths(), s1_fold)
    else:
        rounds = json.load(open(os.path.join(MODELS, "config.json"))).get("stage1_rounds")

    if stage2.USE_CE and "--skip-ce" not in sys.argv:           # cross-encoder: 2 models + OOF scores
        if "--retrain-ce" in sys.argv or not os.path.isdir(cross_encoder.model_dir(len(cross_encoder.CE_FOLDS) - 1)):
            cross_encoder.train_ce(s1_fold)                     # (or trained beforehand on the same folds)
        cross_encoder.score_split("train", s1_fold)

    threshold, f05 = stage2.train_stage2(s1_fold)
    with open(os.path.join(MODELS, "config.json"), "w") as fh:
        json.dump({"threshold": threshold, "oof_f05": f05, "stage1_rounds": rounds,
                   "n_folds": N_FOLDS}, fh, indent=2)
    export_pickle(threshold, f05)
    print(f"[train] OOF F0.5 {f05:.4f} at threshold {threshold}; done in "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
