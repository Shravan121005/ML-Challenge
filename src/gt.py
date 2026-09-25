"""Aligns train ground truth with the prepared parts.

Writes work/train/<src>/part_XXXX_true.npy for source2/source3 parts: for each
query row, the row index (in Source-1 part order) of its true Source-1 entity,
or -1 when it matches nothing. Also work/train/s1_nmatch.npy: number of true
matches of every Source-1 row.
"""
import os

import numpy as np
import pandas as pd

from blocking import part_files
from config import WORK, data_path


def s1_ids(split):
    return pd.concat([pd.read_parquet(p, columns=["entity_id"]) for p in part_files(split, "source1")],
                     ignore_index=True)["entity_id"]


def build_gt():
    ids = s1_ids("train")
    s1_pos = pd.Series(np.arange(len(ids), dtype=np.int32), index=ids.to_numpy())
    gt = pd.read_csv(data_path("train", "ground_truth"), sep="\t", dtype=str, keep_default_na=False)
    ex = gt.assign(cand=gt["matched_entity_ids"].str.split(",")).explode("cand")
    ex = ex[ex["cand"].fillna("") != ""]
    cand_to_s1 = pd.Series(s1_pos.loc[ex["source1_entity_id"].to_numpy()].to_numpy(),
                           index=ex["cand"].to_numpy())
    nmatch = np.bincount(cand_to_s1.to_numpy(), minlength=len(ids)).astype(np.int16)
    np.save(os.path.join(WORK, "train", "s1_nmatch.npy"), nmatch)
    for src in ("source2", "source3"):
        for p in part_files("train", src):
            q = pd.read_parquet(p, columns=["entity_id"])["entity_id"]
            true = cand_to_s1.reindex(q.to_numpy()).fillna(-1).to_numpy().astype(np.int32)
            np.save(p.replace(".parquet", "_true.npy"), true)
    print(f"[gt] {len(cand_to_s1):,} matched pairs; {np.sum(nmatch == 0):,} singletons")


if __name__ == "__main__":
    build_gt()
