"""Measures blocking recall@K on a sample of train query parts.

Usage: python src/evaluate_blocking.py [n_parts_per_source] [key=value ...]
  e.g. python src/evaluate_blocking.py 1 MAX_DF_S1=5000 ALPHA=0.3
"""
import sys
import time

import numpy as np
from joblib import Parallel, delayed

import blocking
from config import N_JOBS


def main():
    n_parts = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for kv in sys.argv[2:]:
        k, v = kv.split("=")
        setattr(blocking, k, type(getattr(blocking, k))(v))
    print({k: getattr(blocking, k) for k in ("CHANNEL_W", "MAX_DF_S1", "ALPHA", "COUNTRY_PENALTY")})
    blocking.build_index("train")
    parts = [p for s in ("source2", "source3") for p in blocking.part_files("train", s)[:n_parts]]
    t0 = time.time()
    Parallel(n_jobs=N_JOBS)(delayed(blocking.block_part)("train", p, 50) for p in parts)
    print(f"blocking {len(parts)} parts: {time.time() - t0:.0f}s")

    hits = {k: 0 for k in (1, 2, 3, 5, 10, 20, 50)}
    n_pos = n_q = 0
    for p in parts:
        true = np.load(p.replace(".parquet", "_true.npy"))
        z = np.load(p.replace(".parquet", "_cand.npz"))
        n_q += len(true)
        n_pos += int((true >= 0).sum())
        hit = z["s1"] == true[z["q"]]
        for k in hits:
            hits[k] += int((hit & (z["rank"] < k)).sum())
    print(f"queries {n_q:,}  matched {n_pos:,}")
    for k, h in hits.items():
        print(f"  recall@{k:<3} {h / n_pos:.4f}   (pairs/query {min(k, 50)})")


if __name__ == "__main__":
    main()
