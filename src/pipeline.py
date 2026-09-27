"""Parallel orchestration shared by train.py and predict.py.

Per query part (250k Source-2/3 rows) a worker process:
  block -> [features -> score] in query-aligned batches -> save probabilities
Only small int/float arrays are kept; features are never materialised for a
whole split, so peak memory is bounded by N_JOBS x one batch.
"""
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor

import blocking
import features
from config import CHANNELS, N_BUCKETS, N_JOBS, WORK

QUERY_BATCH = 25_000           # queries per feature batch (~250k pairs)
_BITS = N_BUCKETS.bit_length() - 1
SOURCES = ("source2", "source3")


def query_parts(split):
    return [(p, int(s[-1])) for s in SOURCES for p in blocking.part_files(split, s)]


# ---------------------------------------------------------------------------
# Stage: blocking + S1 context
# ---------------------------------------------------------------------------
def stage_block(split, use_gpu=False):
    t0 = time.time()
    blocking.build_index(split)
    ix_dir = os.path.join(WORK, split, "index")
    idf = np.load(os.path.join(ix_dir, "idf.npy"))
    features.build_s1_artifacts(split, blocking.part_files(split, "source1"), blocking.load_tokens, idf)
    parts = [p for p, _ in query_parts(split)]
    if use_gpu and blocking.gpu_available():
        n = blocking.block_parts_gpu(split, parts)          # CuPy/cuSPARSE, identical output
    else:
        n = sum(Parallel(n_jobs=N_JOBS)(delayed(blocking.block_part)(split, p) for p in parts))
    n1 = len(np.load(os.path.join(ix_dir, "s1_norm.npy"), mmap_mode="r"))
    rank0, ncand = np.zeros(n1, np.int32), np.zeros(n1, np.int32)
    for p in parts:
        z = np.load(p.replace(".parquet", "_cand.npz"))
        rank0 += np.bincount(z["s1"][z["rank"] == 0], minlength=n1).astype(np.int32)
        ncand += np.bincount(z["s1"], minlength=n1).astype(np.int32)
    get_reusable_executor().shutdown(wait=True)
    np.save(os.path.join(ix_dir, "s1_rank0_count.npy"), rank0)
    np.save(os.path.join(ix_dir, "s1_cand_count.npy"), ncand)
    print(f"[block] {split}: {n:,} candidate pairs, {len(parts)} parts ({time.time() - t0:.0f}s)",
          flush=True)


# ---------------------------------------------------------------------------
# Per-part feature iteration
# ---------------------------------------------------------------------------
def iter_part_features(split, part, q_src, keep_queries=None):
    """Yields (cand_slice, features DataFrame) in query-aligned batches."""
    qdf = features.add_numbers(pd.read_parquet(part))
    indptr, cols, chan = blocking.load_tokens(part)
    colp = chan.astype(np.int32) << _BITS | cols
    q_tot = features.channel_totals(indptr, colp, np.load(os.path.join(WORK, split, "index", "idf.npy"),
                                                         mmap_mode="r"))
    z = dict(np.load(part.replace(".parquet", "_cand.npz")))
    if keep_queries is not None:
        m = keep_queries[z["q"]]
        z = {k: v[m] for k, v in z.items()}
    bounds = np.searchsorted(z["q"], np.arange(0, len(qdf) + QUERY_BATCH, QUERY_BATCH))
    for a, b in zip(bounds[:-1], bounds[1:]):
        if a == b:
            continue
        c = {k: v[a:b] for k, v in z.items()}
        yield c, features.part_features(split, qdf, indptr, colp, q_tot, c, q_src)


def dump_part(split, part, q_src, frac, s1_fold, seed):
    """Training rows for one part: features, label, fold of the candidate S1
    ("fold") and fold of the query's true S1 ("qfold", -1 if unmatched)."""
    true = np.load(part.replace(".parquet", "_true.npy"))
    keep = np.random.default_rng(seed).random(len(true)) < frac
    out = []
    for c, F in iter_part_features(split, part, q_src, keep):
        t = true[c["q"]]
        F["label"] = (c["s1"] == t).astype(np.int8)
        F["fold"] = s1_fold[c["s1"]].astype(np.int8)
        F["qfold"] = np.where(t >= 0, s1_fold[np.maximum(t, 0)], -1).astype(np.int8)
        out.append(F)
    return pd.concat(out, ignore_index=True) if out else None


# Stage-1 feature columns kept per pair for the stage-2 model
S2_COLS = ["blk_score", "blk_rank", "blk_ratio_top1", "name_tset", "name_jw", "addr_tset", "num1_eq",
           "num1_lev", "num1_logdiff", "ov_all_dice", "q_has_num", "s_has_num", "name_len_q",
           "addr_len_q", "country_eq", "ov_g_q", "ov_h_q"]

_MODEL = {}


def _booster(path):
    if path not in _MODEL:
        b = xgb.Booster()
        b.load_model(path)
        b.set_param({"nthread": 1, "device": "cpu"})      # 8 workers must not share the GPU
        _MODEL[path] = b
    return _MODEL[path]


def score_part(split, part, q_src, model_paths, s1_fold=None):
    """Stage-1 probability for every candidate pair of a part.

    With s1_fold (train): out-of-fold - each pair is scored by the model whose
    training excluded its S1 fold. Without (test): mean of all fold models.
    Also stores the S2_COLS features (float16) for stage 2."""
    models = [_booster(p) for p in model_paths]
    names = models[0].feature_names
    probs, keep = [], []
    for c, F in iter_part_features(split, part, q_src):
        X = F[names].to_numpy(np.float32)
        if s1_fold is not None:
            f = s1_fold[c["s1"]]
            p = np.zeros(len(X), np.float32)
            for k, m in enumerate(models):
                sel = f == k
                if sel.any():
                    p[sel] = m.inplace_predict(X[sel])
        else:
            p = np.mean([m.inplace_predict(X) for m in models], axis=0)
        probs.append(p.astype(np.float32))
        keep.append(F[S2_COLS].to_numpy(np.float16))
    p = np.concatenate(probs) if probs else np.zeros(0, np.float32)
    np.save(part.replace(".parquet", "_prob.npy"), p)
    np.save(part.replace(".parquet", "_s2cols.npy"),
            np.concatenate(keep) if keep else np.zeros((0, len(S2_COLS)), np.float16))
    return len(p)


def stage_score(split, model_paths, s1_fold=None):
    t0 = time.time()
    features.ensure_name_dups(split)
    n = sum(Parallel(n_jobs=N_JOBS)(delayed(score_part)(split, p, s, model_paths, s1_fold)
                                    for p, s in query_parts(split)))
    get_reusable_executor().shutdown(wait=True)       # free worker memory before stage 2
    print(f"[score] {split}: {n:,} pairs scored ({time.time() - t0:.0f}s)", flush=True)
