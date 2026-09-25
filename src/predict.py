"""End-to-end inference on the test split -> output/matching_results_v2.tsv and
output/candidate_pairs_v2.tsv, then runs dataset/utils/validate_submission.py.

  prepare (normalise + hash tokens)  ->  blocking (top-K S1 per S2/S3 record)
  -> features + XGBoost score for every candidate pair
  -> assignment: each S2/S3 record goes to its single best S1 if prob >= t

Usage:  python src/predict.py [--skip-prepare] [--skip-block] [--gpu-block] [--threshold T]
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import blocking
import pipeline
from config import MODELS, OUTPUT
from prepare import prepare_split

SPLIT = "test"
MATCH_FILE = os.path.join(OUTPUT, "matching_results_v2.tsv")
CAND_FILE = os.path.join(OUTPUT, "candidate_pairs_v2.tsv")
VALIDATOR = os.path.join(os.path.dirname(OUTPUT), "dataset", "utils", "validate_submission.py")


def query_ids(parts):
    return np.concatenate([pd.read_parquet(p, columns=["entity_id"])["entity_id"].to_numpy(dtype=object)
                           for p in parts])


def write_grouped(path, header, s1_ids, s1_idx, q_idx, q_ids, block=200_000):
    """One row per S1 entity (file order), comma-joined query ids (unique)."""
    order = np.lexsort((q_idx, s1_idx))
    s1_idx, q_idx = s1_idx[order], q_idx[order]
    keep = np.ones(len(s1_idx), bool)
    keep[1:] = (s1_idx[1:] != s1_idx[:-1]) | (q_idx[1:] != q_idx[:-1])     # dedupe
    s1_idx, q_idx = s1_idx[keep], q_idx[keep]
    bounds = np.searchsorted(s1_idx, np.arange(len(s1_ids) + 1))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(header + "\n")
        for b0 in range(0, len(s1_ids), block):
            b1 = min(b0 + block, len(s1_ids))
            ids = q_ids[q_idx[bounds[b0]:bounds[b1]]]
            local = bounds[b0:b1 + 1] - bounds[b0]
            fh.write("".join(f"{s1_ids[i]}\t{','.join(ids[local[i - b0]:local[i - b0 + 1]])}\n"
                             for i in range(b0, b1)))


def main():
    t0 = time.time()
    with open(os.path.join(MODELS, "config.json")) as fh:
        cfg = json.load(fh)
    threshold = float(sys.argv[sys.argv.index("--threshold") + 1]) if "--threshold" in sys.argv \
        else cfg["threshold"]
    if "--skip-prepare" not in sys.argv:
        prepare_split(SPLIT)
    if "--skip-block" not in sys.argv:
        pipeline.stage_block(SPLIT, use_gpu="--gpu-block" in sys.argv)
    pipeline.stage_score(SPLIT, os.path.join(MODELS, "xgb_final.json"))

    parts = [p for p, _ in pipeline.query_parts(SPLIT)]
    s1_ids = query_ids(blocking.part_files(SPLIT, "source1"))
    q_ids = query_ids(parts)
    offsets = np.cumsum([0] + [len(np.load(p.replace(".parquet", "_tok.npz"))["indptr"]) - 1
                               for p in parts])

    # final matches
    best = pipeline.best_per_query(SPLIT)
    assigned = np.concatenate([a for _, a in pipeline.assign(best, threshold)])
    m = assigned >= 0
    os.makedirs(OUTPUT, exist_ok=True)
    write_grouped(MATCH_FILE, "source1_entity_id\tmatched_entity_ids",
                  s1_ids, assigned[m].astype(np.int64), np.flatnonzero(m), q_ids)

    # candidate set = exactly the pairs the model scored
    cs, cq = [], []
    for i, p in enumerate(parts):
        z = np.load(p.replace(".parquet", "_cand.npz"))
        cs.append(z["s1"].astype(np.int64))
        cq.append(z["q"].astype(np.int64) + offsets[i])
    write_grouped(CAND_FILE, "source1_entity_id\tcandidate_entity_ids",
                  s1_ids, np.concatenate(cs), np.concatenate(cq), q_ids)

    n_match = int(m.sum())
    n_s1_hit = len(np.unique(assigned[m]))
    print(f"[predict] threshold {threshold}: {n_match:,} matched S2/S3 records -> "
          f"{n_s1_hit:,}/{len(s1_ids):,} S1 entities with >=1 match "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # Official format check (exit code 0 = PASS)
    rc = subprocess.run([sys.executable, VALIDATOR, "--matching", MATCH_FILE, "--candidate", CAND_FILE,
                         "--test-dir", os.path.join(os.path.dirname(OUTPUT), "dataset", "test")]).returncode
    print(f"[predict] validator exit code {rc} ({'PASS' if rc == 0 else 'FAIL'})", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
