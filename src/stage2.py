"""Stage 2: collective re-scoring of candidate pairs.

Stage 1 judges each (query, S1) pair in isolation. Stage 2 adds context from
all other pairs, computed from stage-1 probabilities (p1):
  * query side  - rank of this S1 among the query's candidates, best alternative
  * S1 side     - rank of this query among everything claiming the S1, strongest
                  other claimant, how many confident claimants it already has
  * agreement   - how many confident claimants of the S1 share THIS query's house
                  number / name vs. the S1's own. Near-duplicate distractor
                  records (171 vs 172, "... southside") disagree with the
                  consensus; genuine noisy copies are typos of it.

Only "live" pairs (p1 >= P_MIN) are re-scored; the rest keep p2 = 0.
Train uses out-of-fold p1 and a 5-fold (by S1) stage-2 CV, so the reported
F0.5 is out-of-fold over every train Source-1 entity.
"""
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from rapidfuzz import fuzz, process

import blocking
import context
import pipeline
from config import CHANNELS, MODELS, N_JOBS, WORK, xgb_train

P_MIN = 0.003
STRONG = 0.5
N_FOLDS = 5
PARAMS2 = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
               device=os.environ.get("ER_XGB_DEVICE") or ("cuda" if xgb.build_info().get("USE_CUDA") else "cpu"),
               max_depth=int(os.environ.get("ER_DEPTH2", 8)), eta=0.05, subsample=0.8, colsample_bytree=0.8,
               min_child_weight=10, nthread=N_JOBS, seed=7)
ROUNDS2 = int(os.environ.get("ER_ROUNDS2", 2000))       # tuned on fold 0: 600 -> 2000 rounds, depth 7 -> 8
USE_CONTEXT = os.environ.get("ER_CONTEXT", "1") == "1"      # cross-record features (context.py)
USE_CE = os.environ.get("ER_CE", "1") == "1"                # cross-encoder score feature (cross_encoder.py)
# score files per part: _ce.npy (MiniLM, cross_encoder.py) and _ce2.npy (xlm-roberta-base, work/v7/ce_kit.py)
CE_KEYS = tuple(os.environ.get("ER_CE_KEYS", "ce,ce2").split(","))


def _h32(values):
    """uint32 hash of strings; empty string -> 0."""
    v = np.asarray(values, dtype=object)
    h = (pd.util.hash_array(v) & np.uint64(0xFFFFFFFF)).astype(np.int64)
    h[v == ""] = 0
    return h


def legal_key(norm_names):
    """uint32 hash of each name's legal-form signature; 0 = none."""
    from text_norm import legal_signature
    return _h32([legal_signature(n) for n in norm_names])


def load_pairs(split):
    """Global table of live pairs + per-query / per-S1 attributes."""
    parts = pipeline.query_parts(split)
    cols = {k: [] for k in ("gq", "s1", "p1", "X") + CE_KEYS}
    q_num, q_core, q_src, q_true, q_core_s, q_addr_s, q_legal = [], [], [], [], [], [], []
    q_numi, q_k1, q_noaddr, q_tok = [], [], [], []
    ch_ids = (CHANNELS.index("n"), CHANNELS.index("a"))
    off = 0
    for p, src in parts:
        qdf = pd.read_parquet(p, columns=["core_name", "addr_c", "norm_name"])
        q_legal.append(legal_key(qdf["norm_name"].to_numpy(object)))
        nums = qdf["addr_c"].astype("str").str.extract(r"(\d+)", expand=False).fillna("").to_numpy(object)
        q_num.append(_h32(nums))
        q_core.append(_h32(qdf["core_name"].to_numpy(object)))
        core = qdf["core_name"].astype("str").to_numpy(object)
        q_k1.append(np.where((nums != "") & (core != ""), _h32(core + "|" + nums), 0))
        q_numi.append(context.first_number(qdf["addr_c"]))
        q_noaddr.append(qdf["addr_c"].astype("str").str.len().to_numpy() == 0)
        q_tok.append(context.token_csr(p.replace(".parquet", "_tok.npz"), ch_ids))
        q_core_s.append(qdf["core_name"].astype("str"))
        q_addr_s.append(qdf["addr_c"].astype("str"))
        q_src.append(np.full(len(qdf), src, np.int8))
        tp = p.replace(".parquet", "_true.npy")
        q_true.append(np.load(tp) if os.path.exists(tp) else np.full(len(qdf), -1, np.int32))
        z = np.load(p.replace(".parquet", "_cand.npz"))
        p1 = np.load(p.replace(".parquet", "_prob.npy"))
        live = p1 >= P_MIN
        X = np.load(p.replace(".parquet", "_s2cols.npy"), mmap_mode="r")
        cols["gq"].append(z["q"][live].astype(np.int64) + off)
        cols["s1"].append(z["s1"][live])
        cols["p1"].append(p1[live])
        cols["X"].append(np.asarray(X[live], np.float32))
        for k in CE_KEYS:                                     # cross-encoder scores (NaN = not routed)
            cep = p.replace(".parquet", f"_{k}.npy")
            cols[k].append(np.load(cep)[live] if USE_CE and os.path.exists(cep)
                           else np.full(int(live.sum()), np.nan, np.float32))
        off += len(qdf)
    t = {k: np.concatenate(v) for k, v in cols.items()}
    q = dict(num=np.concatenate(q_num), core=np.concatenate(q_core), src=np.concatenate(q_src),
             true=np.concatenate(q_true), n=off,
             core_s=pd.concat(q_core_s, ignore_index=True), addr_s=pd.concat(q_addr_s, ignore_index=True),
             legal=np.concatenate(q_legal), num_i=np.concatenate(q_numi), k1=np.concatenate(q_k1),
             noaddr=np.concatenate(q_noaddr))
    q["tok_ptr"], q["tok"], q["tok_ch"] = context.concat_csr(q_tok)
    del q_tok
    s1_parts = blocking.part_files(split, "source1")
    s1 = pd.concat([pd.read_parquet(p, columns=["core_name", "addr_c", "norm_name"]) for p in s1_parts],
                   ignore_index=True)
    s = dict(num=_h32(s1["addr_c"].astype("str").str.extract(r"(\d+)", expand=False).fillna("").to_numpy(object)),
             core=_h32(s1["core_name"].to_numpy(object)), n=len(s1),
             legal=legal_key(s1["norm_name"].to_numpy(object)),
             name_dups=s1["core_name"].map(s1["core_name"].value_counts()).to_numpy(np.float32),
             num_i=context.first_number(s1["addr_c"]))
    s["tok_ptr"], s["tok"], s["tok_ch"] = context.concat_csr(
        [context.token_csr(p.replace(".parquet", "_tok.npz"), ch_ids) for p in s1_parts])
    q["idf"] = np.load(os.path.join(WORK, split, "index", "idf.npy"), mmap_mode="r")
    return t, q, s


def _rank_and_other_max(key, val, return_index=False):
    """Per row: rank of val within its key group (desc), max val of the OTHER
    rows of the group, and (optionally) the row index of that other-max row (-1)."""
    order = np.lexsort((-val, key))
    k, v = key[order], val[order]
    n = len(k)
    start = np.ones(n, bool)
    start[1:] = k[1:] != k[:-1]
    gstart = np.maximum.accumulate(np.where(start, np.arange(n), 0))
    rank = np.arange(n) - gstart
    nxt_pos = np.minimum(gstart + 1, n - 1)
    has_second = (gstart + 1 < n) & (k[nxt_pos] == k)
    second = np.where(has_second, v[nxt_pos], 0)
    other = np.where(rank == 0, second, v[gstart])
    r_out, o_out = np.empty(n, np.int32), np.empty(n, np.float32)
    r_out[order], o_out[order] = rank, other
    if not return_index:
        return r_out, o_out
    other_pos = np.where(rank == 0, np.where(has_second, nxt_pos, -1), gstart)
    i_out = np.empty(n, np.int64)
    i_out[order] = np.where(other_pos >= 0, order[np.maximum(other_pos, 0)], -1)
    return r_out, o_out, i_out


def _pair_sim(strings, a_idx, b_idx, scorer, chunk=1_000_000):
    """rapidfuzz similarity (0..1) between strings[a_idx] and strings[b_idx]; -1 where b_idx < 0."""
    out = np.full(len(a_idx), -1.0, np.float32)
    ok = np.flatnonzero(b_idx >= 0)
    for s in range(0, len(ok), chunk):
        sel = ok[s:s + chunk]
        a = strings.take(a_idx[sel]).tolist()
        b = strings.take(b_idx[sel]).tolist()
        out[sel] = process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32) / 100.0
    return out


def _count_by(key, weight_mask):
    """For each row, number of rows with the same key where weight_mask is True."""
    u, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv, weights=weight_mask.astype(np.float64), minlength=len(u))
    return cnt[inv].astype(np.float32)


def build_features(t, q, s):
    gq, s1, p1 = t["gq"], t["s1"].astype(np.int64), t["p1"]
    q_rank, q_other, q_other_i = _rank_and_other_max(gq, p1, return_index=True)
    s_rank, s_other, s_other_i = _rank_and_other_max(s1, p1, return_index=True)
    strong = (q_rank == 0) & (p1 >= STRONG)
    st = strong.astype(np.float32)
    src = q["src"][gq]
    qn, qc, sn = q["num"][gq], q["core"][gq], s["num"][s1]
    n_strong_s = _count_by(s1, strong)
    n_strong_src = _count_by(s1 * 4 + src, strong)
    _, s_inv = np.unique(s1, return_inverse=True)
    s_sum = np.bincount(s_inv, weights=p1)[s_inv].astype(np.float32)

    F = {
        "p1": p1, "logit_p1": np.log(np.clip(p1, 1e-6, 1 - 1e-6) / (1 - np.clip(p1, 1e-6, 1 - 1e-6))),
        "q_rank": q_rank.astype(np.float32), "q_other_max": q_other, "q_gap": p1 - q_other,
        "q_n_live": _count_by(gq, np.ones(len(gq), bool)),
        "s_rank": s_rank.astype(np.float32), "s_other_max": s_other, "s_gap": p1 - s_other,
        "s_n_live": _count_by(s1, np.ones(len(gq), bool)),
        "s_n_strong": n_strong_s - st,
        "s_n_strong_same_src": n_strong_src - st,
        "s_n_strong_other_src": n_strong_s - n_strong_src,
        "s_sum_p1": s_sum - p1,
        "agree_num_q": _count_by(s1 << 32 | qn, strong) - st,
        "agree_num_s1": _count_by(s1 << 32 | sn, strong) - st * (qn == sn),
        "agree_core_q": _count_by(s1 << 32 | qc, strong) - st,
        "num_eq_s1": ((qn == sn) & (qn != 0)).astype(np.float32),
        "q_no_num": (qn == 0).astype(np.float32), "q_no_name": (qc == 0).astype(np.float32),
        "q_src": src.astype(np.float32),
    }
    # cluster similarity: this query vs the strongest OTHER query claiming the same S1
    rep = np.where(s_other_i >= 0, gq[np.maximum(s_other_i, 0)], -1)
    F["rep_p1"] = np.where(rep >= 0, s_other, -1)
    F["rep_name_tsort"] = _pair_sim(q["core_s"], gq, rep, fuzz.token_sort_ratio)
    F["rep_name_ratio"] = _pair_sim(q["core_s"], gq, rep, fuzz.ratio)
    F["rep_addr_tset"] = _pair_sim(q["addr_s"], gq, rep, fuzz.token_set_ratio)
    F["rep_num_eq"] = np.where(rep >= 0, ((qn == q["num"][np.maximum(rep, 0)]) & (qn != 0)), -1)
    F["rep_same_src"] = np.where(rep >= 0, src == q["src"][np.maximum(rep, 0)], -1)
    # legal-suffix agreement: core names strip "llc"/"inc"/"pvt ltd", but S1 entities
    # sharing a generic core name often differ exactly in that suffix
    q_leg = q["legal"][gq]
    s_leg = s["legal"][s1]
    F["legal_eq"] = np.where((q_leg != 0) & (s_leg != 0), q_leg == s_leg, -1)
    F["legal_q_has"] = (q_leg != 0).astype(np.float32)
    F["s_name_dups"] = s["name_dups"][s1]                    # #S1 sharing this core name
    # how contested is the query's runner-up S1?
    alt_s1 = np.where(q_other_i >= 0, s1[np.maximum(q_other_i, 0)], -1)
    F["alt_s_n_strong"] = np.where(alt_s1 >= 0, n_strong_s[np.maximum(q_other_i, 0)], -1)
    if USE_CONTEXT:
        F.update(context.context_features(gq, s1, p1, q_rank, strong, q, s, q["idf"]))
    for k in CE_KEYS:
        ce = t[k]
        if not np.isfinite(ce).any():
            continue
        ce0 = np.nan_to_num(ce, nan=-1.0)
        _, ce_q_other = _rank_and_other_max(gq, ce0)
        _, ce_s_other = _rank_and_other_max(s1, ce0)
        F[k] = ce
        F[k + "_logit"] = np.log(np.clip(ce, 1e-6, 1 - 1e-6) / (1 - np.clip(ce, 1e-6, 1 - 1e-6)))
        F[k + "_q_gap"] = np.where(np.isfinite(ce), ce0 - ce_q_other, np.nan)
        F[k + "_s_other"] = np.where(np.isfinite(ce), ce_s_other, np.nan)
    X = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in F.items()})
    for j, c in enumerate(pipeline.S2_COLS):
        X["s1f_" + c] = t["X"][:, j]
    return X


def best_assignment(n_q, gq, s1, p, threshold):
    """Each query -> its highest-p S1 if p >= threshold, else -1."""
    order = np.lexsort((-p, gq))
    first = np.ones(len(order), bool)
    first[1:] = gq[order][1:] != gq[order][:-1]
    sel = order[first]
    out = np.full(n_q, -1, np.int32)
    ok = p[sel] >= threshold
    out[gq[sel][ok]] = s1[sel][ok]
    return out


def expected_f_assignment(n_q, n_s1, gq, s1, p, floor=0.05):
    """Per-S1 decision maximising expected F0.5 (plug-in approximation).

    Each query first picks its highest-p S1 (one-to-one constraint). For S1 s
    with claimed queries sorted by p (p_1 >= p_2 >= ...):
        E[F | link top k] ~= 1.25 * sum_{i<=k} p_i / (0.25 * A_s + k),  k >= 1
        E[F | link none]  ~= prod_j (1 - p_j)       (s is a singleton)
    where A_s = sum of p over ALL live pairs of s (expected #true matches) and
    p_j runs over all live pairs of s."""
    order = np.lexsort((-p, gq))
    first = np.ones(len(order), bool)
    first[1:] = gq[order][1:] != gq[order][:-1]
    b = order[first & (p[order] >= floor)]                  # best claim of each query
    bq, bs, bp = gq[b], s1[b].astype(np.int64), p[b]

    A = np.bincount(s1, weights=p, minlength=n_s1)
    log_single = np.bincount(s1, weights=np.log1p(-np.clip(p, 0, 1 - 1e-6)), minlength=n_s1)
    o = np.lexsort((-bp, bs))
    bq, bs, bp = bq[o], bs[o], bp[o]
    start = np.ones(len(bs), bool)
    start[1:] = bs[1:] != bs[:-1]
    gstart = np.maximum.accumulate(np.where(start, np.arange(len(bs)), 0))
    k = np.arange(len(bs)) - gstart + 1
    csum = np.cumsum(bp)
    tp = csum - np.where(gstart > 0, csum[np.maximum(gstart - 1, 0)], 0)
    ef = 1.25 * tp / (0.25 * A[bs] + k)
    # best k per S1 (max over its prefix), compared with linking nothing
    best_ef = np.full(n_s1, -1.0)
    np.maximum.at(best_ef, bs, ef)
    kbest = np.zeros(n_s1, np.int64)
    at_best = ef >= best_ef[bs] - 1e-12
    np.maximum.at(kbest, bs[at_best], k[at_best])            # largest k attaining the max
    kbest[best_ef <= np.exp(log_single)] = 0
    take = k <= kbest[bs]
    out = np.full(n_q, -1, np.int32)
    out[bq[take]] = bs[take]
    return out


def mc_expected_f_assignment(n_q, n_s1, gq, s1, p, n_draw=200, floor=0.05, seed=0, contested=(0.02, 0.98)):
    """expected_f_assignment, but each contested S1's link count k is chosen by
    the TRUE expected F0.5, E[1.25 TP_k / (0.25 |Y| + k)], estimated from
    n_draw joint samples of the truth instead of the plug-in ratio of means.

    A sample assigns every query to at most one of its live S1s with the
    probabilities p (scaled down when they sum above 1), so the mutual
    exclusivity of a query's candidates is respected. S1s whose claims and
    other live pairs are all outside `contested` keep the plug-in decision."""
    base = expected_f_assignment(n_q, n_s1, gq, s1, p, floor)
    s1 = s1.astype(np.int64)
    lo, hi = contested
    hot = np.zeros(n_s1, bool)
    hot[s1[(p >= lo) & (p <= hi)]] = True
    m = hot[s1]
    if not m.any():
        return base
    # claims: best S1 of each query (as in expected_f_assignment), restricted to hot S1s
    order = np.lexsort((-p, gq))
    first = np.ones(len(order), bool)
    first[1:] = gq[order][1:] != gq[order][:-1]
    b = order[first & (p[order] >= floor)]
    b = b[hot[s1[b]]]
    o = np.lexsort((-p[b], s1[b]))
    b = b[o]
    bs, bq = s1[b], gq[b]
    start = np.ones(len(bs), bool)
    start[1:] = bs[1:] != bs[:-1]
    gstart = np.maximum.accumulate(np.where(start, np.arange(len(bs)), 0))
    k = np.arange(len(bs)) - gstart + 1                         # rank of the claim within its S1
    # live pairs of queries touching hot S1s, for sampling the truth
    qm = np.zeros(n_q, bool)
    qm[gq[m]] = True
    sel = np.flatnonzero(qm[gq])
    sg, ss, sp = gq[sel], s1[sel], p[sel].astype(np.float64)
    so = np.argsort(sg, kind="stable")
    sg, ss, sp = sg[so], ss[so], sp[so]
    cs = np.cumsum(sp)
    st_ = np.ones(len(sg), bool)
    st_[1:] = sg[1:] != sg[:-1]
    gst = np.maximum.accumulate(np.where(st_, np.arange(len(sg)), 0))
    cum = cs - np.where(gst > 0, cs[np.maximum(gst - 1, 0)], 0)
    tot = np.bincount(sg, weights=sp, minlength=n_q)
    rng = np.random.default_rng(seed)
    ef = np.zeros(len(bs))
    ef_none = np.zeros(n_s1)
    # map each claim to its row in the sampling table
    key_tab = sg * np.int64(n_s1) + ss
    ko = np.argsort(key_tab, kind="stable")
    claim_row = ko[np.searchsorted(key_tab[ko], bq * np.int64(n_s1) + bs)]
    for _ in range(n_draw):
        u = (rng.random(n_q) * np.maximum(1.0, tot))[sg]
        hit = (cum > u) & (cum - sp <= u)                       # the one true S1 of each query (or none)
        Y = np.bincount(ss[hit], minlength=n_s1)
        yc = hit[claim_row].astype(np.float64)
        tp = np.cumsum(yc)
        tp -= np.where(gstart > 0, tp[np.maximum(gstart - 1, 0)], 0)
        ef += 1.25 * tp / (0.25 * Y[bs] + k)
        ef_none += (Y == 0)
    ef /= n_draw
    ef_none /= n_draw
    best_ef = np.full(n_s1, -1.0)
    np.maximum.at(best_ef, bs, ef)
    kbest = np.zeros(n_s1, np.int64)
    at_best = ef >= best_ef[bs] - 1e-12
    np.maximum.at(kbest, bs[at_best], k[at_best])
    kbest[best_ef <= ef_none] = 0
    out = base.copy()
    out[np.isin(out, np.flatnonzero(hot))] = -1                 # re-decide every hot S1
    take = k <= kbest[bs]
    out[bq[take]] = bs[take]
    return out


def em_label_shift(gq, p, n_q, pi_ref, groups=None, iters=100):
    """Saerens-style EM for label shift at query level ("matched to one of its live
    candidates"). Test has many more unmatched decoy records than train, so the
    train-calibrated p2 is too eager there. Per group (country) EM estimates the
    test prior; each query's candidate probabilities are rescaled so they sum to
    the adjusted posterior. Validated on train by removing matched queries: the
    estimated prior matched the true one to 1e-4. -> (adjusted p, {group: prior})"""
    P = np.clip(np.bincount(gq, weights=p.astype(np.float64), minlength=n_q), 1e-6, 1 - 1e-6)
    live = np.bincount(gq, minlength=n_q) > 0
    groups = np.zeros(n_q, np.int8) if groups is None else groups
    r = P.copy()
    priors = {}
    for g in pd.unique(groups[live]):
        m = live & (groups == g)
        pi = pi_ref
        for _ in range(iters):
            w1, w0 = pi / pi_ref, (1 - pi) / (1 - pi_ref)
            rg = w1 * P[m] / (w1 * P[m] + w0 * (1 - P[m]))
            pi = rg.mean()
        r[m] = rg
        priors[g] = float(pi)
    return (p * (r / P)[gq]).astype(np.float32), priors


def train_live_prior():
    """Mean query-level match probability over live train queries (OOF p2); equals
    the true live prior when stage 2 is calibrated (0.9234 vs 0.9234 for v7)."""
    z = np.load(os.path.join(WORK, "train", "stage2_oof.npz"))
    n_q = int(z["n_q"])
    P = np.bincount(z["gq"], weights=z["p2"].astype(np.float64), minlength=n_q)
    live = np.bincount(z["gq"], minlength=n_q) > 0
    return float(np.clip(P[live], 0, 1).mean())


def simulated_f(n_q, n_s1, gq, s1, p, assigned, groups, n_draw=3, seed=0):
    """Model-simulated macro F0.5 of `assigned`: truths are sampled from p (each
    query belongs to at most one live S1). Only live pairs can be true, so this
    ignores blocking misses (about -0.005 on train). -> {group label: score}"""
    from evaluation import macro_f05
    o = np.argsort(gq, kind="stable")
    g, ss, pp = gq[o], s1[o].astype(np.int64), p[o].astype(np.float64)
    cs = np.cumsum(pp)
    st = np.ones(len(g), bool)
    st[1:] = g[1:] != g[:-1]
    gst = np.maximum.accumulate(np.where(st, np.arange(len(g)), 0))
    cum = cs - np.where(gst > 0, cs[np.maximum(gst - 1, 0)], 0)
    tot = np.bincount(g, weights=pp, minlength=n_q)
    rng = np.random.default_rng(seed)
    res = {k: 0.0 for k in ["all"] + list(pd.unique(groups))}
    for _ in range(n_draw):
        u = (rng.random(n_q) * np.maximum(1.0, tot))[g]
        hit = (cum > u) & (cum - pp <= u)
        truth = np.full(n_q, -1, np.int64)
        truth[g[hit]] = ss[hit]
        for k in res:
            res[k] += macro_f05(assigned, truth, n_s1, np.ones(n_s1, bool) if k == "all" else groups == k) / n_draw
    return res


def train_stage2(s1_fold):
    from evaluation import macro_f05
    t, q, s = load_pairs("train")
    X = build_features(t, q, s)
    y = (t["s1"] == q["true"][t["gq"]]).astype(np.int8)
    fold = s1_fold[t["s1"]]
    qt = q["true"][t["gq"]]
    qfold = np.where(qt >= 0, s1_fold[np.maximum(qt, 0)], -1)
    print(f"[stage2] live pairs {len(X):,}, positives {int(y.sum()):,}, features {X.shape[1]}", flush=True)
    p2 = np.zeros(len(X), np.float32)
    for f in range(N_FOLDS):
        tr = (fold != f) & (qfold != f)
        bst = xgb_train(PARAMS2, lambda: xgb.QuantileDMatrix(X[tr], y[tr]), ROUNDS2)
        p2[fold == f] = bst.inplace_predict(X[fold == f])
        bst.save_model(os.path.join(MODELS, f"stage2_f{f}.json"))
        print(f"[stage2] fold {f} done", flush=True)
    imp = pd.Series(bst.get_score(importance_type="gain")).sort_values(ascending=False)
    print("[stage2] top features:\n", imp.head(15).round(1).to_string(), flush=True)

    all_s1 = np.ones(s["n"], bool)
    res = {}
    for name, pp in (("stage1", t["p1"]), ("stage2", p2)):
        for th in np.round(np.arange(0.3, 0.91, 0.05), 2):
            res[(name, float(th))] = macro_f05(best_assignment(q["n"], t["gq"], t["s1"], pp, th),
                                               q["true"], s["n"], all_s1)
    for name in ("stage1", "stage2"):
        r = {k[1]: round(v, 4) for k, v in res.items() if k[0] == name}
        b = max(r, key=r.get)
        print(f"[stage2] OOF F0.5 {name}: best t={b} -> {r[b]}   {r}", flush=True)
    best_t = max((k[1] for k in res if k[0] == "stage2"), key=lambda th: res[("stage2", th)])
    ef = macro_f05(expected_f_assignment(q["n"], s["n"], t["gq"], t["s1"], p2), q["true"], s["n"], all_s1)
    print(f"[stage2] OOF F0.5 stage2 + expected-F decision: {ef:.5f}", flush=True)
    np.savez(os.path.join(WORK, "train", "stage2_oof.npz"), gq=t["gq"], s1=t["s1"], p1=t["p1"], p2=p2,
             n_q=q["n"], n_s1=s["n"])
    mc = macro_f05(mc_expected_f_assignment(q["n"], s["n"], t["gq"], t["s1"], p2), q["true"], s["n"], all_s1)
    print(f"[stage2] OOF F0.5 stage2 + Monte-Carlo expected-F decision: {mc:.5f}", flush=True)
    best = max((("expected_f_mc", mc), ("expected_f", ef), (best_t, res[("stage2", best_t)])), key=lambda x: x[1])
    return best


def predict_stage2(split):
    t, q, s = load_pairs(split)
    X = build_features(t, q, s)
    p2 = np.zeros(len(X), np.float32)
    for f in range(N_FOLDS):
        b = xgb.Booster()
        b.load_model(os.path.join(MODELS, f"stage2_f{f}.json"))
        p2 += b.inplace_predict(X[b.feature_names]) / N_FOLDS      # exact training columns
    return t, q, s, p2
