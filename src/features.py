"""Stage 3: pair features for (query record, Source-1 candidate).

All computations are vectorised over arrays of pairs:
  * string similarities with rapidfuzz.process.cpdist (C++ element-wise)
  * IDF-weighted token overlap per blocking channel via a sort-based set
    intersection on (pair_id, token) int64 keys - no Python loops per pair.
S1 strings and tokens are memory-mapped (Arrow IPC / .npy) so that the
parallel workers share a single copy through the OS page cache.
"""
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from config import CHANNELS, N_BUCKETS, WORK

N_CH = len(CHANNELS)
_BUCKET_BITS = N_BUCKETS.bit_length() - 1
PAIR_BATCH = 150_000

STR_COLS = ["country", "core_name", "norm_name", "addr_c", "dom", "nums"]


def add_numbers(df: pd.DataFrame) -> pd.DataFrame:
    nums = df["addr_c"].astype("str").str.findall(r"\d+")
    df["nums"] = nums.str.join(" ").fillna("")
    df["num1"] = nums.str[0].fillna("")
    return df


# ---------------------------------------------------------------------------
# Source-1 side artefacts (built once per split, memory-mapped afterwards)
# ---------------------------------------------------------------------------
def build_s1_artifacts(split, s1_parts, load_tokens, idf):
    d = os.path.join(WORK, split, "index")
    s1 = pd.concat([pd.read_parquet(p) for p in s1_parts], ignore_index=True)
    s1 = add_numbers(s1)
    feather.write_feather(pa.Table.from_pandas(s1[STR_COLS + ["num1"]], preserve_index=False),
                          os.path.join(d, "s1.arrow"), compression="uncompressed")
    ptrs, colp, off = [np.zeros(1, np.int64)], [], 0
    for p in s1_parts:
        ip, c, ch = load_tokens(p)
        ptrs.append(ip[1:] + off)
        off += len(c)
        colp.append(ch.astype(np.int32) << _BUCKET_BITS | c)
    indptr, colp = np.concatenate(ptrs), np.concatenate(colp)
    np.save(os.path.join(d, "s1_tok_indptr.npy"), indptr)
    np.save(os.path.join(d, "s1_tok_colp.npy"), colp)
    np.save(os.path.join(d, "s1_chan_tot.npy"), channel_totals(indptr, colp, idf))


def channel_totals(indptr, colp, idf):
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    w = idf[colp & (N_BUCKETS - 1)]
    return np.bincount(rows * N_CH + (colp >> _BUCKET_BITS), weights=w,
                       minlength=n * N_CH).reshape(n, N_CH).astype(np.float32)


_S1 = {}


def s1_side(split):
    if split not in _S1:
        d = os.path.join(WORK, split, "index")
        ld = lambda n: np.load(os.path.join(d, n + ".npy"), mmap_mode="r")
        tbl = feather.read_table(os.path.join(d, "s1.arrow"), memory_map=True)
        _S1[split] = dict(tbl=tbl, indptr=ld("s1_tok_indptr"), colp=ld("s1_tok_colp"),
                          chan_tot=ld("s1_chan_tot"), idf=ld("idf"),
                          rank0=ld("s1_rank0_count"), ncand=ld("s1_cand_count"))
    return _S1[split]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _gather(indptr, data, rows):
    """Concatenate CSR rows `rows`; returns (pair_index, values)."""
    starts = np.asarray(indptr[rows])
    lens = np.asarray(indptr[rows + 1]) - starts
    pair = np.repeat(np.arange(len(rows), dtype=np.int64), lens)
    offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    return pair, np.asarray(data[np.repeat(starts, lens) + offs])


def token_overlap(q_indptr, q_colp, qi, s_indptr, s_colp, si, idf):
    """IDF weight of tokens shared by each pair, per channel -> (P, N_CH)."""
    pq, cq = _gather(q_indptr, q_colp, qi)
    ps, cs = _gather(s_indptr, s_colp, si)
    keys = np.concatenate([pq << 31 | cq, ps << 31 | cs.astype(np.int64)])
    keys.sort()
    dup = keys[1:][keys[1:] == keys[:-1]]
    pair, colp = dup >> 31, (dup & 0x7FFFFFFF)
    w = idf[colp & (N_BUCKETS - 1)]
    return np.bincount(pair * N_CH + (colp >> _BUCKET_BITS), weights=w,
                       minlength=len(qi) * N_CH).reshape(len(qi), N_CH)


def _cp(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=1, dtype=np.float32) / (
        100.0 if scorer in (fuzz.ratio, fuzz.token_sort_ratio, fuzz.token_set_ratio,
                            fuzz.partial_ratio) else 1.0)


def _num_suffix(a, b):
    return np.array([bool(x) and bool(y) and (x.endswith(y) or y.endswith(x))
                     for x, y in zip(a, b)], dtype=np.float32)


# ---------------------------------------------------------------------------
# Main entry: features for all candidate pairs of one query part
# ---------------------------------------------------------------------------
def part_features(split, qdf, q_indptr, q_colp, q_tot, cand, q_src):
    """Features for a batch of candidate pairs.

    qdf/q_indptr/q_colp/q_tot describe the whole query part; `cand` (q, s1,
    score, rank) must contain *all* candidates of the queries it covers so the
    per-query context features are exact."""
    S = s1_side(split)
    idf = S["idf"]
    qi, si = cand["q"].astype(np.int64), cand["s1"].astype(np.int64)
    score, rank = cand["score"], cand["rank"].astype(np.float32)
    n_q = len(qdf)

    # --- blocking context --------------------------------------------------
    top1 = np.zeros(n_q, np.float32)
    top2 = np.zeros(n_q, np.float32)
    top1[qi[rank == 0]] = score[rank == 0]
    top2[qi[rank == 1]] = score[rank == 1]
    nc = np.bincount(qi, minlength=n_q)
    F = {
        "blk_score": score, "blk_rank": rank,
        "blk_ratio_top1": score / np.maximum(top1[qi], 1e-6),
        "blk_margin": np.where(rank == 0, score - top2[qi], score - top1[qi]),
        "blk_top1": top1[qi], "blk_ncand": nc[qi].astype(np.float32),
        "s1_rank0_count": np.asarray(S["rank0"])[si].astype(np.float32),
        "s1_cand_count": np.asarray(S["ncand"])[si].astype(np.float32),
        "q_src": np.full(len(qi), q_src, np.float32),
    }

    # --- strings -----------------------------------------------------------
    s1t = S["tbl"].take(pa.array(si))
    q = {c: qdf[c].to_numpy(dtype=object)[qi] for c in STR_COLS + ["num1"]}
    s = {c: np.array(s1t.column(c).to_pylist(), dtype=object) for c in STR_COLS + ["num1"]}

    F["country_eq"] = (q["country"] == s["country"]).astype(np.float32)
    qc, sc = q["core_name"].tolist(), s["core_name"].tolist()
    for nm, sc_fn in (("ratio", fuzz.ratio), ("tsort", fuzz.token_sort_ratio),
                      ("tset", fuzz.token_set_ratio), ("partial", fuzz.partial_ratio),
                      ("jw", JaroWinkler.normalized_similarity),
                      ("lev", Levenshtein.normalized_similarity)):
        F["name_" + nm] = _cp(qc, sc, sc_fn)
    F["fname_tset"] = _cp(q["norm_name"].tolist(), s["norm_name"].tolist(), fuzz.token_set_ratio)
    s_concat = [x.replace(" ", "") for x in sc]
    q_dom = [d if d else "" for d in q["dom"]]
    F["dom_partial"] = np.where(np.array([bool(d) for d in q_dom]),
                                _cp(q_dom, s_concat, fuzz.partial_ratio), -1).astype(np.float32)
    q_len = np.array([len(x) for x in qc], np.float32)
    s_len = np.array([len(x) for x in sc], np.float32)
    F["name_len_q"], F["name_len_s"] = q_len, s_len
    F["name_first_eq"] = np.array([bool(a) and a.split()[0] == (b.split() or [""])[0]
                                   for a, b in zip(qc, sc)], np.float32)

    qa, sa = q["addr_c"].tolist(), s["addr_c"].tolist()
    for nm, sc_fn in (("ratio", fuzz.ratio), ("tsort", fuzz.token_sort_ratio),
                      ("tset", fuzz.token_set_ratio), ("partial", fuzz.partial_ratio)):
        F["addr_" + nm] = _cp(qa, sa, sc_fn)
    F["addr_len_q"] = np.array([len(x) for x in qa], np.float32)
    F["addr_len_s"] = np.array([len(x) for x in sa], np.float32)
    F["nums_tset"] = _cp(q["nums"].tolist(), s["nums"].tolist(), fuzz.token_set_ratio)
    F["nums_ratio"] = _cp(q["nums"].tolist(), s["nums"].tolist(), fuzz.ratio)
    F["num1_eq"] = ((q["num1"] == s["num1"]) & (q["num1"] != "")).astype(np.float32)
    F["num1_suffix"] = _num_suffix(q["num1"], s["num1"])
    F["q_has_num"] = (q["num1"] != "").astype(np.float32)

    # --- IDF-weighted token overlap per channel ------------------------------
    s_tot = S["chan_tot"]
    shared = np.empty((len(qi), N_CH), np.float32)
    for b in range(0, len(qi), PAIR_BATCH):
        sl = slice(b, b + PAIR_BATCH)
        shared[sl] = token_overlap(q_indptr, q_colp, qi[sl], S["indptr"], S["colp"], si[sl], idf)
    qt, st = q_tot[qi], np.asarray(s_tot[si])
    for j, ch in enumerate(CHANNELS):
        F[f"ov_{ch}"] = shared[:, j]
        F[f"ov_{ch}_q"] = np.where(qt[:, j] > 0, shared[:, j] / np.maximum(qt[:, j], 1e-6), -1)
        F[f"ov_{ch}_s"] = np.where(st[:, j] > 0, shared[:, j] / np.maximum(st[:, j], 1e-6), -1)
    tq, ts, tsh = qt.sum(1), st.sum(1), shared.sum(1)
    F["ov_all_q"] = tsh / np.maximum(tq, 1e-6)
    F["ov_all_s"] = tsh / np.maximum(ts, 1e-6)
    F["ov_all_dice"] = 2 * tsh / np.maximum(tq + ts, 1e-6)

    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in F.items()})
