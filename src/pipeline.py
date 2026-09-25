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


def dump_part(split, part, q_src, frac, val_mask, seed):
    """Training rows for one part: features + label, only train-fold S1."""
    true = np.load(part.replace(".parquet", "_true.npy"))
    rng = np.random.default_rng(seed)
    keep = rng.random(len(true)) < frac
    keep &= (true < 0) | ~val_mask[np.maximum(true, 0)]          # true S1 not in val fold
    out = []
    for c, F in iter_part_features(split, part, q_src, keep):
        m = ~val_mask[c["s1"]]                                   # candidate S1 not in val fold
        F = F[m].reset_index(drop=True)
        F["label"] = (c["s1"][m] == true[c["q"][m]]).astype(np.int8)
        out.append(F)
    return pd.concat(out, ignore_index=True) if out else None


_MODEL = {}


def _booster(path):
    if path not in _MODEL:
        b = xgb.Booster()
        b.load_model(path)
        b.set_param({"nthread": 1})
        _MODEL[path] = b
    return _MODEL[path]


def score_part(split, part, q_src, model_path):
    bst = _booster(model_path)
    names = bst.feature_names
    probs = []
    for c, F in iter_part_features(split, part, q_src):
        probs.append(bst.inplace_predict(F[names].to_numpy(np.float32)))
    p = np.concatenate(probs).astype(np.float32) if probs else np.zeros(0, np.float32)
    np.save(part.replace(".parquet", "_prob.npy"), p)
    return len(p)


def stage_score(split, model_path):
    t0 = time.time()
    n = sum(Parallel(n_jobs=N_JOBS)(delayed(score_part)(split, p, s, model_path)
                                    for p, s in query_parts(split)))
    print(f"[score] {split}: {n:,} pairs scored ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Assignment: every Source-2/3 record goes to at most ONE Source-1 entity
# ---------------------------------------------------------------------------
def best_per_query(split):
    """Returns per-part lists of (best_s1, best_prob, second_prob) for each query."""
    res = []
    for p, _ in query_parts(split):
        z = np.load(p.replace(".parquet", "_cand.npz"))
        prob = np.load(p.replace(".parquet", "_prob.npy"))
        nq = len(np.load(p.replace(".parquet", "_tok.npz"))["indptr"]) - 1
        order = np.lexsort((-prob, z["q"]))
        q, s1, pr = z["q"][order], z["s1"][order], prob[order]
        first = np.ones(len(q), bool)
        first[1:] = q[1:] != q[:-1]
        second = np.zeros(len(q), bool)
        second[1:] = first[:-1] & ~first[1:]
        best_s1 = np.full(nq, -1, np.int32)
        best_p = np.zeros(nq, np.float32)
        sec_p = np.zeros(nq, np.float32)
        best_s1[q[first]] = s1[first]
        best_p[q[first]] = pr[first]
        sec_p[q[second]] = pr[second]
        res.append((p, best_s1, best_p, sec_p))
    return res


def assign(best, threshold):
    """-> (query part, per-query assigned S1 index or -1)"""
    return [(p, np.where(bp >= threshold, bs, -1)) for p, bs, bp, _ in best]
