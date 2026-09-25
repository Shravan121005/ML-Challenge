"""Vectorised macro F0.5 exactly as defined by the challenge.

Per Source-1 entity: F0.5 of its predicted set vs true set; a singleton scores
1.0 for an empty prediction and 0.0 otherwise. Averaged over the evaluated S1.
"""
import numpy as np
import pandas as pd


def macro_f05(pred_s1, true_s1, n_s1, eval_mask):
    """pred_s1 / true_s1: per query record the S1 row it is assigned to (-1 = none)."""
    pred_s1, true_s1 = np.asarray(pred_s1), np.asarray(true_s1)
    pp = np.bincount(pred_s1[pred_s1 >= 0], minlength=n_s1)
    ap = np.bincount(true_s1[true_s1 >= 0], minlength=n_s1)
    hit = (pred_s1 >= 0) & (pred_s1 == true_s1)
    tp = np.bincount(pred_s1[hit], minlength=n_s1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(pp > 0, tp / pp, 0.0)
        r = np.where(ap > 0, tp / ap, 0.0)
        f = np.where(tp > 0, 1.25 * p * r / (0.25 * p + r), 0.0)
    f = np.where(ap == 0, (pp == 0).astype(float), f)
    return float(f[eval_mask].mean())


def evaluate_predictions(predictions_df, gt_df):
    """Score a matching_results-style DataFrame against a ground-truth DataFrame."""
    def to_sets(col):
        return col.fillna("").astype(str).map(lambda m: {x for x in m.split(",") if x})
    g = dict(zip(gt_df["source1_entity_id"], to_sets(gt_df["matched_entity_ids"])))
    scores = []
    for s1, pred in zip(predictions_df["source1_entity_id"], to_sets(predictions_df["matched_entity_ids"])):
        gt = g.get(s1, set())
        if not gt:
            scores.append(1.0 if not pred else 0.0)
            continue
        tp = len(pred & gt)
        if tp == 0:
            scores.append(0.0)
            continue
        p, r = tp / len(pred), tp / len(gt)
        scores.append(1.25 * p * r / (0.25 * p + r))
    return float(np.mean(scores))
