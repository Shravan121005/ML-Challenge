"""Stage 3b (part 1): export the xlm-roberta cross-encoder kit (texts + labels + folds).

The kit is self-contained, so it can run on any CUDA machine (for v8 we ran it on a
laptop with an RTX 3050 while this machine ran stage 2). Writes <WORK>/ce2_kit/:
  kit_train.parquet   training pairs (text_q, text_s, label, grp)       grp = S1-fold group 0/1
  kit_score.parquet   pairs to score (text_q, text_s, model, prio)       model = which CE scores it
  ce2_kit.py          the training / scoring script (copied)
and keeps the row mapping in <WORK>/ce2_map.npz (used by ce2_import.py).

Pairs: every live pair with stage-1 probability in [LO, HI] (train and test), which
covers 90% of the wrong links and 98.6% of the missed matches of v7. Train pairs are
scored by the model that did NOT see their S1 fold group (out-of-fold); test pairs by
the model chosen by S1 parity. prio = |logit p1|, so the kit scores the most
uncertain pairs first under its time budget (the same cutoff for train and test).

Needs stage-1 probabilities for train and test (after train.py / predict.py scoring).
Usage: python src/ce2_export.py
"""
import os
import shutil
import time

import numpy as np
import pandas as pd

import cross_encoder as ce
from config import WORK

LO, HI = 0.005, 0.995
N_TRAIN = 1_200_000              # per group (the kit uses as many as its time budget allows)
KIT = os.path.join(WORK, "ce2_kit")


def main():
    os.makedirs(KIT, exist_ok=True)
    t0 = time.time()
    ce.ROUTE_LO, ce.ROUTE_HI = LO, HI
    s1_fold = np.load(os.path.join(WORK, "train", "s1_fold.npy"))
    rng = np.random.default_rng(1)

    # ---------------- train split: training pairs + pairs to score
    part, row, gq, s1, p1 = ce.routed_table("train")
    true = ce._true_train()
    y = (s1 == true[gq]).astype(np.int8)
    qt = true[gq]
    qfold = np.where(qt >= 0, s1_fold[np.maximum(qt, 0)], -1)
    grp = np.isin(s1_fold[s1], ce.CE_FOLDS[1]).astype(np.int8)            # S1-fold group of the pair
    print(f"train band pairs {len(gq):,} ({y.mean():.1%} positive) ({time.time() - t0:.0f}s)", flush=True)

    tr_idx = []
    for g, folds in enumerate(ce.CE_FOLDS):
        m = (grp == g) & (np.isin(qfold, folds) | (qfold < 0))
        tr_idx.append(rng.choice(np.flatnonzero(m), min(N_TRAIN, int(m.sum())), replace=False))
    tr_idx = np.concatenate(tr_idx)
    tr_idx = tr_idx[rng.permutation(len(tr_idx))]
    qa, sa = ce.pair_texts("train", gq[tr_idx], s1[tr_idx])
    pd.DataFrame({"text_q": qa, "text_s": sa, "label": y[tr_idx], "grp": grp[tr_idx]}).to_parquet(
        os.path.join(KIT, "kit_train.parquet"), compression="zstd", index=False)
    del qa, sa
    print(f"kit_train: {len(tr_idx):,} pairs ({time.time() - t0:.0f}s)", flush=True)

    def prio(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.abs(np.log(p / (1 - p))).astype(np.float32)

    rows = []
    qa, sa = ce.pair_texts("train", gq, s1, check=False)
    rows.append(pd.DataFrame({"text_q": qa, "text_s": sa, "model": (1 - grp).astype(np.int8),  # out-of-fold model
                              "prio": prio(p1), "split": np.zeros(len(gq), np.int8)}))
    del qa, sa
    print(f"train score pairs {len(gq):,} ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- test split
    part_t, row_t, gq_t, s1_t, p1_t = ce.routed_table("test")
    qa, sa = ce.pair_texts("test", gq_t, s1_t, check=False)
    rows.append(pd.DataFrame({"text_q": qa, "text_s": sa, "model": (s1_t % 2).astype(np.int8),
                              "prio": prio(p1_t), "split": np.ones(len(gq_t), np.int8)}))
    del qa, sa
    print(f"test score pairs {len(gq_t):,} ({time.time() - t0:.0f}s)", flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(os.path.join(KIT, "kit_score.parquet"), compression="zstd",
                                                  index=False)
    np.savez(os.path.join(WORK, "ce2_map.npz"), part_tr=part, row_tr=row, part_te=part_t, row_te=row_t,
             n_tr=len(gq), n_te=len(gq_t))
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ce2_kit.py"), os.path.join(KIT, "ce2_kit.py"))
    print(f"kit written to {KIT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
