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
from text_norm import legal_signature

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
    stale = os.path.join(d, "s1_name_dups.npy")          # depends on S1 core names: rebuild
    if os.path.exists(stale):
        os.remove(stale)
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


def ensure_name_dups(split):
    """#S1 entities sharing each core name. Call in the main process before workers start."""
    d = os.path.join(WORK, split, "index")
    path = os.path.join(d, "s1_name_dups.npy")
    if not os.path.exists(path):
        core = feather.read_table(os.path.join(d, "s1.arrow"), columns=["core_name"]).column(0).to_pandas()
        np.save(path, core.map(core.value_counts()).to_numpy(np.float32))


_S1 = {}


def s1_side(split):
    if split not in _S1:
        d = os.path.join(WORK, split, "index")
        ld = lambda n: np.load(os.path.join(d, n + ".npy"), mmap_mode="r")
        tbl = feather.read_table(os.path.join(d, "s1.arrow"), memory_map=True)
        _S1[split] = dict(name_dups=ld("s1_name_dups"), tbl=tbl, indptr=ld("s1_tok_indptr"), colp=ld("s1_tok_colp"),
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


UNMATCHED_CH = ("n", "a")          # channels for "rarest unmatched word" features


def _max_unmatched(keys, shared_keys, n_pairs, idf):
    """Max IDF of tokens in `keys` not in `shared_keys`, per (pair, channel in UNMATCHED_CH)."""
    un = keys[~np.isin(keys, shared_keys, assume_unique=False)]
    pair, colp = un >> 31, un & 0x7FFFFFFF
    ch = colp >> _BUCKET_BITS
    out = np.zeros((n_pairs, len(UNMATCHED_CH)), np.float32)
    for j, c in enumerate(UNMATCHED_CH):
        m = ch == CHANNELS.index(c)
        np.maximum.at(out[:, j], pair[m], np.asarray(idf[colp[m] & (N_BUCKETS - 1)], np.float32))
    return out


def token_overlap(q_indptr, q_colp, qi, s_indptr, s_colp, si, idf):
    """Per pair: IDF weight of shared tokens per channel (P, N_CH), and the max
    IDF of an unmatched query / S1 token for channels in UNMATCHED_CH."""
    pq, cq = _gather(q_indptr, q_colp, qi)
    ps, cs = _gather(s_indptr, s_colp, si)
    kq = np.unique(pq << 31 | cq)
    ks = np.unique(ps << 31 | cs.astype(np.int64))
    dup = np.intersect1d(kq, ks, assume_unique=True)
    pair, colp = dup >> 31, (dup & 0x7FFFFFFF)
    w = idf[colp & (N_BUCKETS - 1)]
    shared = np.bincount(pair * N_CH + (colp >> _BUCKET_BITS), weights=w,
                         minlength=len(qi) * N_CH).reshape(len(qi), N_CH)
    return shared, _max_unmatched(kq, dup, len(qi), idf), _max_unmatched(ks, dup, len(qi), idf)


def number_features(qn, sn):
    """Detailed first-house-number comparison (strings of digits, '' = none)."""
    qn, sn = np.asarray(qn, dtype=object), np.asarray(sn, dtype=object)
    both = (qn != "") & (sn != "")
    qi = pd.to_numeric(pd.Series(qn).str.slice(0, 9), errors="coerce").to_numpy(np.float64)
    si = pd.to_numeric(pd.Series(sn).str.slice(0, 9), errors="coerce").to_numpy(np.float64)
    diff = np.abs(qi - si)
    lev = process.cpdist(qn.tolist(), sn.tolist(), scorer=Levenshtein.distance, workers=1).astype(np.float32)
    contain = np.array([bool(a) and bool(b) and (a in b or b in a) for a, b in zip(qn, sn)], np.float32)
    first = np.array([bool(a) and bool(b) and a[0] == b[0] for a, b in zip(qn, sn)], np.float32)
    last = np.array([bool(a) and bool(b) and a[-1] == b[-1] for a, b in zip(qn, sn)], np.float32)
    lq = np.array([len(x) for x in qn], np.float32)
    ls = np.array([len(x) for x in sn], np.float32)
    na = lambda v: np.where(both, v, -1).astype(np.float32)
    return {
        "num1_logdiff": na(np.log1p(np.nan_to_num(diff, nan=1e9))),
        "num1_reldiff": na(np.nan_to_num(diff / np.maximum(np.maximum(qi, si), 1), nan=1.0)),
        "num1_lev": na(lev), "num1_contain": na(contain), "num1_first_eq": na(first),
        "num1_last_eq": na(last), "num1_len_diff": na(lq - ls), "s_has_num": (sn != "").astype(np.float32),
    }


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
    q_sig = np.array([legal_signature(x) for x in q["norm_name"]], dtype=object)
    s_sig = np.array([legal_signature(x) for x in s["norm_name"]], dtype=object)
    F["legal_eq"] = np.where((q_sig != "") & (s_sig != ""), q_sig == s_sig, -1)
    F["legal_q_has"], F["legal_s_has"] = (q_sig != ""), (s_sig != "")
    F["fname_exact"] = q["norm_name"] == s["norm_name"]
    F["s_name_dups"] = np.log1p(np.asarray(S["name_dups"])[si])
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
    F.update(number_features(q["num1"], s["num1"]))

    # --- IDF-weighted token overlap per channel ------------------------------
    s_tot = S["chan_tot"]
    shared = np.empty((len(qi), N_CH), np.float32)
    unq = np.empty((len(qi), len(UNMATCHED_CH)), np.float32)
    uns = np.empty((len(qi), len(UNMATCHED_CH)), np.float32)
    for b in range(0, len(qi), PAIR_BATCH):
        sl = slice(b, b + PAIR_BATCH)
        shared[sl], unq[sl], uns[sl] = token_overlap(q_indptr, q_colp, qi[sl], S["indptr"], S["colp"],
                                                     si[sl], idf)
    for j, ch in enumerate(UNMATCHED_CH):
        F[f"unm_max_{ch}_q"], F[f"unm_max_{ch}_s"] = unq[:, j], uns[:, j]
    qt, st = q_tot[qi], np.asarray(s_tot[si])
    for j, ch in enumerate(CHANNELS):
        F[f"ov_{ch}"] = shared[:, j]
        F[f"ov_{ch}_q"] = np.where(qt[:, j] > 0, shared[:, j] / np.maximum(qt[:, j], 1e-6), -1)
        F[f"ov_{ch}_s"] = np.where(st[:, j] > 0, shared[:, j] / np.maximum(st[:, j], 1e-6), -1)
        if ch in ("n", "a", "b"):
            F[f"unm_{ch}_q"] = qt[:, j] - shared[:, j]              # unmatched IDF mass
            F[f"unm_{ch}_s"] = st[:, j] - shared[:, j]
    tq, ts, tsh = qt.sum(1), st.sum(1), shared.sum(1)
    F["ov_all_q"] = tsh / np.maximum(tq, 1e-6)
    F["ov_all_s"] = tsh / np.maximum(ts, 1e-6)
    F["ov_all_dice"] = 2 * tsh / np.maximum(tq + ts, 1e-6)

    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in F.items()})
