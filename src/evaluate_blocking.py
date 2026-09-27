"""Measures blocking recall vs candidate volume on a sample of train query parts,
with the production adaptive-depth rule (blocking.topk_rows).

Usage: python src/evaluate_blocking.py [n_parts_per_source] [key=value ...]
  key: any blocking hyper-parameter (K_MIN=8, RATIO=0.5, MAX_DF_S1=5000)
       or W_<channel> for a channel weight (W_k=0 switches the k channel off)
"""
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import blocking
from config import N_JOBS


def main():
    n_parts = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for kv in sys.argv[2:]:
        k, v = kv.split("=")
        if k.startswith("W_"):
            blocking.CHANNEL_W[k[2:]] = float(v)
        else:
            setattr(blocking, k, type(getattr(blocking, k))(v))
    print({k: getattr(blocking, k) for k in ("CHANNEL_W", "MAX_DF_S1", "MAX_DF_GRAM", "TOP_K", "K_MIN", "RATIO")},
          flush=True)
    blocking.build_index("train")
    parts = [p for s in ("source2", "source3") for p in blocking.part_files("train", s)[:n_parts]]
    t0 = time.time()
    # settings travel as arguments: module globals set here do not reach the workers
    Parallel(n_jobs=N_JOBS)(delayed(_block)(p, dict(blocking.CHANNEL_W),
                                            {k: getattr(blocking, k) for k in ("TOP_K", "K_MIN", "RATIO")})
                            for p in parts)
    print(f"blocking {len(parts)} parts: {time.time() - t0:.0f}s")

    n_pos = n_q = n_pairs = hit_all = 0
    pos_addr = hit_addr = 0
    for p in parts:
        true = np.load(p.replace(".parquet", "_true.npy"))
        z = np.load(p.replace(".parquet", "_cand.npz"))
        has_addr = pd.read_parquet(p, columns=["addr_c"])["addr_c"].fillna("").str.len().to_numpy() > 0
        n_q += len(true)
        n_pairs += len(z["q"])
        pos = true >= 0
        n_pos += int(pos.sum())
        found = np.zeros(len(true), bool)
        found[z["q"][z["s1"] == true[z["q"]]]] = True
        hit_all += int(found.sum())
        pos_addr += int((pos & has_addr).sum())
        hit_addr += int((found & has_addr).sum())
    print(f"queries {n_q:,}  matched {n_pos:,}  pairs/query {n_pairs / n_q:.2f}")
    print(f"  recall {hit_all / n_pos:.5f}   recall (queries with an address) {hit_addr / pos_addr:.5f}")


def _block(part, chan_w, depth):
    blocking.CHANNEL_W.update(chan_w)
    for k, v in depth.items():
        setattr(blocking, k, v)
    blocking._IDX.clear()
    return blocking.block_part("train", part, k=depth["TOP_K"])


if __name__ == "__main__":
    main()
