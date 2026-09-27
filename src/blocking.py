"""Stage 2: candidate generation (blocking).

Reverse blocking: every Source-2/3 record is a *query* against an index of
Source-1 records. Each record is a sparse vector of hashed tokens
(name words, concatenated name, address words, housenumber_street bigrams)
weighted by IDF x channel weight. Candidate score = sparse dot product, so:
  * word order does not matter      ("Suma Pacific" ~ "Pacific Suma")
  * extra / missing words only cost their IDF   ("The Amazon" ~ "Amazon")
  * a record with a foreign-script or junk name is still found via address.

Scale: tokens whose Source-1 frequency exceeds MAX_DF_S1 are left out of the
matmul (they are useless for ranking and dominate the cost). The transposed
index is written to .npy files and memory-mapped by all worker processes, so
the OS shares one copy. Queries are processed in chunks of SUB_BATCH rows, so
peak memory per worker is bounded regardless of dataset size.

Usage:  python src/blocking.py train|test
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed

from config import CHANNELS, N_JOBS, WORK

# ---- hyper-parameters ------------------------------------------------------
CHANNEL_W = {"n": 1.0, "c": 1.0, "a": 0.8, "b": 1.2, "s": 1.0, "p": 0.4, "d": 0.5, "g": 0.25, "h": 0.2,
             "k": 1.0, "m": 0.5, "f": 0.3}
MAX_DF_S1 = 2000        # drop tokens more frequent than this in Source 1
MAX_DF_GRAM = 300       # stricter cap for char 4-gram channels (g, h): only rare grams
TOP_K = 100             # max candidates per query (adaptive, see topk_rows)
K_MIN = 8               # always keep the best K_MIN
RATIO = 0.55            # ...plus any candidate scoring >= RATIO x the query's best
ALPHA = 0.5             # S1 length normalisation: score / |s1|^ALPHA
COUNTRY_PENALTY = 0.5   # multiplier when country labels differ (open set)
SUB_BATCH = 2000        # query rows per sparse matmul
# ----------------------------------------------------------------------------


def _chan_w():
    return np.array([CHANNEL_W[c] for c in CHANNELS], dtype=np.float32)


def country_codes(series) -> np.ndarray:
    """Stable int64 code for an arbitrary (open-set) country string."""
    return pd.util.hash_array(np.asarray(series, dtype=object)).view(np.int64)


def part_files(split, src):
    return sorted(glob.glob(os.path.join(WORK, split, src, "part_????.parquet")))


def load_tokens(parquet_path):
    z = np.load(parquet_path.replace(".parquet", "_tok.npz"))
    return z["indptr"], z["cols"], z["chan"]


def idf_vector(split):
    df = np.load(os.path.join(WORK, split, "df.npy")).astype(np.float64)
    n_docs = sum(len(load_tokens(p)[0]) - 1
                 for s in ("source1", "source2", "source3") for p in part_files(split, s))
    return np.log((n_docs + 1) / (df + 1)).astype(np.float32)


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------
def build_index(split):
    t0 = time.time()
    out = os.path.join(WORK, split, "index")
    os.makedirs(out, exist_ok=True)
    idf = idf_vector(split)
    cw = _chan_w()

    ptrs, cols, chans, ccs = [], [], [], []
    offset = 0
    for p in part_files(split, "source1"):
        ip, c, ch = load_tokens(p)
        ptrs.append(ip[1:] + offset if ptrs else ip + offset)
        offset += len(c)
        cols.append(c)
        chans.append(ch)
        ccs.append(country_codes(pd.read_parquet(p, columns=["country"])["country"]))
    indptr = np.concatenate(ptrs)
    cols = np.concatenate(cols)
    chans = np.concatenate(chans)
    n1 = len(indptr) - 1

    df_s1 = np.bincount(cols, minlength=len(idf))
    cap = np.array([MAX_DF_GRAM if c in ("g", "h") else MAX_DF_S1 for c in CHANNELS])
    keep = df_s1[cols] <= cap[chans]
    vocab = np.unique(cols[keep]).astype(np.int32)
    w = idf[cols] * cw[chans]
    w[~keep] = 0.0
    col_id = np.searchsorted(vocab, cols)
    col_id[~keep] = 0
    M = sp.csr_matrix((w, col_id, indptr), shape=(n1, len(vocab)))
    M.eliminate_zeros()
    M.sum_duplicates()
    s1_norm = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel()).astype(np.float32)
    s1_norm[s1_norm == 0] = 1.0
    IT = M.T.tocsr()

    np.save(os.path.join(out, "it_data.npy"), IT.data.astype(np.float32))
    np.save(os.path.join(out, "it_indices.npy"), IT.indices.astype(np.int32))
    np.save(os.path.join(out, "it_indptr.npy"), IT.indptr.astype(np.int64))
    np.save(os.path.join(out, "vocab.npy"), vocab)
    np.save(os.path.join(out, "idf.npy"), idf)
    np.save(os.path.join(out, "s1_norm.npy"), s1_norm)
    np.save(os.path.join(out, "s1_country.npy"), np.concatenate(ccs))
    print(f"[index] {split}: {n1:,} S1 rows, vocab {len(vocab):,}, nnz {IT.nnz:,} "
          f"({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Query side (runs in worker processes; index is memory-mapped once per process)
# ---------------------------------------------------------------------------
_IDX = {}


def _index(split):
    if split not in _IDX:
        d = os.path.join(WORK, split, "index")
        ld = lambda n: np.load(os.path.join(d, n + ".npy"), mmap_mode="r")
        vocab = ld("vocab")
        it = sp.csr_matrix((ld("it_data"), ld("it_indices"), ld("it_indptr")),
                           shape=(len(vocab), len(ld("s1_norm"))), copy=False)
        _IDX[split] = dict(IT=it, vocab=np.asarray(vocab), idf=ld("idf"),
                           norm_pow=np.asarray(ld("s1_norm")) ** ALPHA,
                           s1_cc=np.asarray(ld("s1_country")))
    return _IDX[split]


def query_matrix(ix, indptr, cols, chan):
    vocab = ix["vocab"]
    pos = np.searchsorted(vocab, cols)
    pos_c = np.minimum(pos, len(vocab) - 1)
    valid = vocab[pos_c] == cols
    w = np.asarray(ix["idf"][cols]) * _chan_w()[chan]
    w[~valid] = 0.0
    Q = sp.csr_matrix((w.astype(np.float32), pos_c, indptr), shape=(len(indptr) - 1, len(vocab)))
    Q.eliminate_zeros()
    Q.sum_duplicates()
    return Q


def topk_rows(R, k):
    """Adaptive top-k of every CSR row -> (row, col, score, rank).

    Keeps the best K_MIN candidates, plus any further candidate (up to rank k)
    whose score is >= RATIO x the row's best score. Queries with many near-ties
    (common names, transliterated names) get a deep list; clear-cut queries a
    short one. Measured on train: recall 98.5% at ~10 candidates/query, vs
    97.1% for a fixed top-10."""
    counts = np.diff(R.indptr)
    rows = np.repeat(np.arange(R.shape[0], dtype=np.int32), counts)
    order = np.lexsort((-R.data, rows))            # rows stay grouped (CSR order)
    rank = np.arange(len(order)) - R.indptr[rows]
    data = R.data[order]
    best = data[R.indptr[rows]]                     # first entry of each row = its max
    keep = (rank < K_MIN) | ((rank < k) & (data >= RATIO * best))
    return rows[keep], R.indices[order][keep], data[keep], rank[keep].astype(np.int16)


def block_part(split, parquet_path, k=TOP_K):
    ix = _index(split)
    indptr, cols, chan = load_tokens(parquet_path)
    q_cc = country_codes(pd.read_parquet(parquet_path, columns=["country"])["country"])
    Q = query_matrix(ix, indptr, cols, chan)
    out = []
    for s in range(0, Q.shape[0], SUB_BATCH):
        R = (Q[s:s + SUB_BATCH] @ ix["IT"]).tocsr()
        rows = np.repeat(np.arange(R.shape[0]), np.diff(R.indptr))
        R.data /= ix["norm_pow"][R.indices]
        R.data[ix["s1_cc"][R.indices] != q_cc[s + rows]] *= COUNTRY_PENALTY
        r, c, v, rk = topk_rows(R, k)
        out.append((r + s, c, v, rk))
    q, s1, score, rank = (np.concatenate(x) for x in zip(*out)) if out else ([],) * 4
    res = dict(q=q.astype(np.int32), s1=s1.astype(np.int32),
               score=score.astype(np.float32), rank=rank)
    np.savez(parquet_path.replace(".parquet", "_cand.npz"), **res)
    return len(q)


# ---------------------------------------------------------------------------
# GPU path (CuPy / cuSPARSE): same maths, one process, index resident in VRAM
# ---------------------------------------------------------------------------
GPU_SUB_BATCH = 4000


def gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def block_parts_gpu(split, parts, k=TOP_K, suffix="_cand.npz"):
    import cupy as cp
    import cupyx.scipy.sparse as csp

    ix = _index(split)
    IT = ix["IT"]
    IT_g = csp.csr_matrix((cp.asarray(IT.data), cp.asarray(IT.indices),
                           cp.asarray(IT.indptr.astype(np.int32))), shape=IT.shape)
    norm_pow = cp.asarray(ix["norm_pow"].astype(np.float32))
    s1_cc = cp.asarray(ix["s1_cc"])
    total = 0
    for p in parts:
        indptr, cols, chan = load_tokens(p)
        q_cc = cp.asarray(country_codes(pd.read_parquet(p, columns=["country"])["country"]))
        Q = query_matrix(ix, indptr, cols, chan)
        out = []
        for s in range(0, Q.shape[0], GPU_SUB_BATCH):
            Qb = Q[s:s + GPU_SUB_BATCH]
            R = csp.csr_matrix((cp.asarray(Qb.data), cp.asarray(Qb.indices),
                                cp.asarray(Qb.indptr.astype(np.int32))), shape=Qb.shape) @ IT_g
            R.sum_duplicates()
            n_r = R.shape[0]
            rows = cp.repeat(cp.arange(n_r, dtype=cp.int32), cp.diff(R.indptr).astype(cp.int64))
            data = R.data / norm_pow[R.indices]
            data = cp.where(s1_cc[R.indices] != q_cc[s + rows], data * COUNTRY_PENALTY, data)
            order = cp.lexsort(cp.stack([-data, rows]))
            rank = cp.arange(len(order)) - R.indptr[rows].astype(cp.int64)
            best = data[order][R.indptr[rows]]
            keep = (rank < K_MIN) | ((rank < k) & (data[order] >= RATIO * best))
            out.append((cp.asnumpy(rows[keep]) + s, cp.asnumpy(R.indices[order][keep]),
                        cp.asnumpy(data[order][keep]), cp.asnumpy(rank[keep]).astype(np.int16)))
            del R, rows, data, order, rank, keep
        q, s1, score, rank = (np.concatenate(x) for x in zip(*out))
        np.savez(p.replace(".parquet", suffix), q=q.astype(np.int32), s1=s1.astype(np.int32),
                 score=score.astype(np.float32), rank=rank)
        total += len(q)
    cp.get_default_memory_pool().free_all_blocks()
    return total


def run_blocking(split, sources=("source2", "source3")):
    t0 = time.time()
    build_index(split)
    parts = [p for s in sources for p in part_files(split, s)]
    n = sum(Parallel(n_jobs=N_JOBS)(delayed(block_part)(split, p) for p in parts))
    print(f"[blocking] {split}: {n:,} candidate pairs from {len(parts)} parts "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    for sp_ in (sys.argv[1:] or ["train", "test"]):
        run_blocking(sp_)
