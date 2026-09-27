"""Out-of-fold evaluation report for the current train run (work/<ER_WORK>/train).

Uses stage2_oof.npz written by train.py (out-of-fold p2 over ALL train Source-1
entities) and the exact competition metric. Reports:
  * blocking ceiling B: score of a perfect matcher restricted to the candidates
    (per S1 with m true matches, k retrieved: 5k / (4k + m); singletons 1)
  * actual macro F0.5 with the production decision rule, and B - F
  * loss decomposition by cause (per non-singleton S1:
      1 - F = (0.25 FN + FP) / (1.25 TP + 0.25 FN + FP), split exactly)
  * loss by segment: country, empty-address involvement, name collisions,
    number of true matches

Usage: python src/analyze_errors.py [--mc]      (--mc: Monte-Carlo expected-F decision)
"""
import sys

import numpy as np
import pandas as pd

import blocking
import pipeline
import stage2
from config import WORK
from evaluation import macro_f05


def load(split="train"):
    z = np.load(f"{WORK}/{split}/stage2_oof.npz")
    true, in_cand, noaddr = [], [], []
    for p, _ in pipeline.query_parts(split):
        t = np.load(p.replace(".parquet", "_true.npy"))
        c = np.load(p.replace(".parquet", "_cand.npz"))
        ic = np.zeros(len(t), bool)
        ic[c["q"][c["s1"] == t[c["q"]]]] = True
        true.append(t)
        in_cand.append(ic)
        noaddr.append(pd.read_parquet(p, columns=["addr_c"])["addr_c"].fillna("").str.len().to_numpy() == 0)
    return z, np.concatenate(true), np.concatenate(in_cand), np.concatenate(noaddr)


def main():
    z, true, in_cand, noaddr = load()
    gq, s1, p2 = z["gq"], z["s1"].astype(np.int64), z["p2"]
    n_q, n1 = int(z["n_q"]), int(z["n_s1"])
    decide = stage2.mc_expected_f_assignment if "--mc" in sys.argv else stage2.expected_f_assignment
    assigned = decide(n_q, n1, gq, s1, p2)
    tq = true >= 0
    m = np.bincount(true[tq], minlength=n1)
    k = np.bincount(true[tq & in_cand], minlength=n1)
    B = np.where(m == 0, 1.0, 5 * k / np.maximum(4 * k + m, 1)).mean()
    F = macro_f05(assigned, true, n1, np.ones(n1, bool))
    print(f"blocking ceiling B {B:.5f}   actual F0.5 {F:.5f}   matcher/decision gap B-F {B - F:.5f}")

    live_true = np.zeros(n_q, bool)
    live_true[gq[s1 == true[gq]]] = True
    order = np.lexsort((-p2, gq))
    first = np.ones(len(order), bool)
    first[1:] = gq[order][1:] != gq[order][:-1]
    best_s1 = np.full(n_q, -1, np.int64)
    best_s1[gq[order[first]]] = s1[order[first]]
    cat = np.full(n_q, "", object)
    cat[tq & ~in_cand] = "FN_block"
    cat[tq & in_cand & ~live_true] = "FN_pruned"
    mm = tq & live_true & (assigned != true)
    cat[mm & (assigned >= 0)] = "FN_stolen"
    cat[mm & (assigned < 0) & (best_s1 == true)] = "FN_dropped_best"
    cat[mm & (assigned < 0) & (best_s1 != true)] = "FN_dropped_other"
    fp_q = (assigned >= 0) & (assigned != true)

    def bc(x):
        return np.bincount(x, minlength=n1).astype(np.float64)

    ap, pp, tp = bc(true[tq]), bc(assigned[assigned >= 0]), bc(assigned[tq & (assigned == true)])
    fn, fp = ap - tp, pp - tp
    single = ap == 0
    den = 1.25 * tp + 0.25 * fn + fp
    loss = np.where(single, (pp > 0).astype(float), (0.25 * fn + fp) / np.maximum(den, 1e-9))
    w = np.maximum(0.25 * fn + fp, 1e-9)
    share = {c: np.where(single, 0, loss * 0.25 * bc(true[cat == c]) / w)
             for c in ("FN_block", "FN_pruned", "FN_stolen", "FN_dropped_best", "FN_dropped_other")}
    share["FP_unmatched_record"] = np.where(single, 0, loss * bc(assigned[fp_q & ~tq]) / w)
    share["FP_other_s1_record"] = np.where(single, 0, loss * bc(assigned[fp_q & tq]) / w)
    share["singleton_linked"] = np.where(single, loss, 0)
    print(f"\nloss {loss.mean() * 100:.3f} points; by cause (points, share):")
    for c, v in sorted(share.items(), key=lambda kv: -kv[1].sum()):
        print(f"  {c:<20} {v.sum() / n1 * 100:6.3f}  {v.sum() / max(loss.sum(), 1e-9):6.1%}")

    s1df = pd.concat([pd.read_parquet(p, columns=["core_name", "country"])
                      for p in blocking.part_files("train", "source1")], ignore_index=True)
    dups = s1df["core_name"].map(s1df["core_name"].value_counts()).to_numpy()
    has_noaddr = bc(true[tq & noaddr]) > 0
    segs = {"country": s1df["country"].to_numpy(object),
            "has empty-address match": np.where(has_noaddr, "yes", "no"),
            "S1 name shared by": pd.cut(dups, [0, 1, 3, 10, 10**9], labels=["1", "2-3", "4-10", ">10"]).astype(str),
            "true matches": pd.cut(ap, [-1, 0, 1, 2, 4, 10**6], labels=["0", "1", "2", "3-4", "5+"]).astype(str)}
    for name, lab in segs.items():
        df = pd.DataFrame({"g": lab, "loss": loss})
        g = df.groupby("g")["loss"]
        out = pd.DataFrame({"n": g.size(), "F0.5": 1 - g.mean(), "points_lost": g.sum() / n1 * 100})
        print(f"\nby {name}:\n{out.round(4).to_string()}")


if __name__ == "__main__":
    main()
