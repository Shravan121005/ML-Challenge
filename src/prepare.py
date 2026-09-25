"""Stage 1: normalise every source file and hash its blocking tokens.

For each (split, source) this writes, in parallel chunks of CHUNK rows:
    work/<split>/<src>/part_XXXX.parquet   normalised strings per record
    work/<split>/<src>/part_XXXX_tok.npz   CSR of hashed blocking tokens
                                           (indptr, cols, channel)
and finally work/<split>/df.npy: document frequency of every hash bucket over
all three sources of the split (used for IDF weights).

Usage:  python src/prepare.py train|test
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import CHANNELS, CHUNK, N_BUCKETS, N_JOBS, WORK, data_path
from text_norm import blocking_tokens, prepare_frame

_CH_ID = {c: i for i, c in enumerate(CHANNELS)}


def hash_tokens(prep: pd.DataFrame):
    """Returns CSR (indptr, cols, channel) of hashed tokens for each row."""
    toks, lens = [], np.empty(len(prep), dtype=np.int64)
    for i, (core, addr, dom) in enumerate(zip(prep["core_name"], prep["addr_c"], prep["dom"])):
        t = blocking_tokens(core, addr, dom)
        toks.extend(t)
        lens[i] = len(t)
    indptr = np.zeros(len(prep) + 1, dtype=np.int64)
    np.cumsum(lens, out=indptr[1:])
    arr = np.array(toks, dtype=object)
    # pd.util.hash_array is stable across processes/runs (fixed siphash key).
    cols = (pd.util.hash_array(arr) % np.uint64(N_BUCKETS)).astype(np.int32)
    chan = np.array([_CH_ID[t[0]] for t in toks], dtype=np.int8)
    return indptr, cols, chan


def process_part(df: pd.DataFrame, out_prefix: str):
    prep = prepare_frame(df)
    indptr, cols, chan = hash_tokens(prep)
    for c in ["entity_id", "country", "norm_name", "core_name", "addr_c", "dom"]:
        prep[c] = prep[c].astype("str")
    prep.to_parquet(out_prefix + ".parquet", index=False)
    np.savez(out_prefix + "_tok.npz", indptr=indptr, cols=cols, chan=chan)
    # Binary DF contribution: count each bucket once per record.
    rows = np.repeat(np.arange(len(prep)), np.diff(indptr))
    uniq = np.unique(rows.astype(np.int64) * N_BUCKETS + cols)
    return np.bincount((uniq % N_BUCKETS).astype(np.int64), minlength=N_BUCKETS).astype(np.int32)


def prepare_split(split: str):
    t0 = time.time()
    df_total = np.zeros(N_BUCKETS, dtype=np.int64)
    for src in ("source1", "source2", "source3"):
        out_dir = os.path.join(WORK, split, src)
        os.makedirs(out_dir, exist_ok=True)
        for f in glob.glob(os.path.join(out_dir, "part_*")):
            os.remove(f)
        raw = pd.read_csv(data_path(split, src), sep="\t", dtype=str,
                          keep_default_na=False, engine="pyarrow")
        n = len(raw)
        jobs = (delayed(process_part)(raw.iloc[s:s + CHUNK], os.path.join(out_dir, f"part_{s // CHUNK:04d}"))
                for s in range(0, n, CHUNK))
        for dfc in Parallel(n_jobs=N_JOBS, return_as="generator")(jobs):
            df_total += dfc
        del raw
        print(f"[prepare] {split}/{src}: {n:,} rows  ({time.time() - t0:.0f}s)", flush=True)
    np.save(os.path.join(WORK, split, "df.npy"), df_total.astype(np.int32))
    print(f"[prepare] {split} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for sp in (sys.argv[1:] or ["train", "test"]):
        prepare_split(sp)
