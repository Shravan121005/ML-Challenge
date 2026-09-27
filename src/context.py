"""Cross-record ("context") features for stage 2.

Stage 1 compares a query with one Source-1 record. These features also look
at the OTHER records that confidently claim the same Source-1 entity:

  deviation support  query words that are NOT in the S1 record but appear in
                     another confident copy of it (rebrands / aliases such as
                     "Fayepyra formerly ..." seen in a sibling copy; shared
                     address spellings)
  copy-of-copy       the other claimant whose address is most similar to the
                     query: decoys are often a real copy with one name word
                     replaced, so they share its exact address text
  siblings           other queries with the same (core name, house number):
                     how many are confidently linked to this S1 vs another
  house number edit  digit deletion vs numeric shift (1518->151 is a typo,
                     111->120 is usually a neighbouring decoy)
  empty address      how contested an address-less query is

Evidence always comes from the fixed set of confident stage-1 claims, and a
query never counts as its own support.
"""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

SHIFT = np.int64(1 << 25)          # token buckets are < 2^25
CONF = 0.9                         # confident claim: the query's top S1 with p1 >= CONF
TARGET_MAX_P1 = 0.999              # context is computed for pairs below this p1


def _explode(ptr, idx):
    """Rows of a CSR selection: (owner position, element position) for every
    element of rows idx."""
    lens = ptr[idx + 1] - ptr[idx]
    owner = np.repeat(np.arange(len(idx), dtype=np.int64), lens)
    start = np.repeat(ptr[idx], lens)
    within = np.arange(len(owner), dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
    return owner, start + within


def _lookup(sorted_keys, keys):
    pos = np.searchsorted(sorted_keys, keys)
    pos = np.minimum(pos, len(sorted_keys) - 1)
    return pos, sorted_keys[pos] == keys


def deviation_support(gq, s1, conf, target, q, s, idf):
    """Per target pair: counts of query name/address words missing from the S1
    record, and how many of those appear in other confident claimants' records."""
    n_t = len(target)
    out = {k: np.full(len(gq), -1, np.float32) for k in
           ("dev_n_name", "dev_sup_name", "dev_unsup_idf_name", "dev_n_addr", "dev_sup_addr",
            "dev_unsup_idf_addr", "miss_n_name", "miss_idf_name")}
    if n_t == 0:
        return out
    # S1 (entity, token) keys
    s_rows = np.arange(len(s["tok_ptr"]) - 1, dtype=np.int64)
    so, sp = _explode(s["tok_ptr"], s_rows)
    s_keys = np.unique(so * SHIFT + s["tok"][sp])
    # confident claimant (entity, token) keys with multiplicity
    ci = np.flatnonzero(conf)
    co, cp = _explode(q["tok_ptr"], gq[ci].astype(np.int64))
    c_keys, c_cnt = np.unique(s1[ci][co] * SHIFT + q["tok"][cp], return_counts=True)
    del co, cp
    # target pairs: query tokens
    to, tp = _explode(q["tok_ptr"], gq[target].astype(np.int64))
    tok, ch = q["tok"][tp], q["tok_ch"][tp]
    key = s1[target][to].astype(np.int64) * SHIFT + tok
    _, in_s = _lookup(s_keys, key)
    pos, in_c = _lookup(c_keys, key)
    sup = np.where(in_c, c_cnt[pos], 0) - conf[target][to]       # never count the query itself
    dev = ~in_s
    w = idf[tok]
    for c, name in ((0, "name"), (1, "addr")):
        m = dev & (ch == c)
        out["dev_n_" + name][target] = np.bincount(to[m], minlength=n_t)
        out["dev_sup_" + name][target] = np.bincount(to[m & (sup > 0)], minlength=n_t)
        mx = np.zeros(n_t, np.float32)
        u = m & (sup <= 0)
        np.maximum.at(mx, to[u], w[u])
        out["dev_unsup_idf_" + name][target] = mx
    # S1 name words the query lacks (dropped words), weighted by rarity
    so_t, sp_t = _explode(s["tok_ptr"], s1[target].astype(np.int64))
    s_name = s["tok_ch"][sp_t] == 0
    so_t, sp_t = so_t[s_name], sp_t[s_name]
    q_keys = np.unique(to * SHIFT + tok)                          # (target row, token)
    _, have = _lookup(q_keys, so_t * SHIFT + s["tok"][sp_t])
    miss = ~have
    out["miss_n_name"][target] = np.bincount(so_t[miss], minlength=n_t)
    mx = np.zeros(n_t, np.float32)
    np.maximum.at(mx, so_t[miss], idf[s["tok"][sp_t][miss]])
    out["miss_idf_name"][target] = mx
    return out


def copy_of_copy(gq, s1, strong, target, q):
    """For each target pair: the OTHER strong claimant of the same S1 whose
    address is most similar to the query's (similarity, exact equality, name
    similarity to that claimant, number of other strong claimants)."""
    out = {k: np.full(len(gq), -1, np.float32) for k in ("oc_n", "oc_addr_max", "oc_addr_eq", "oc_name_sim")}
    si = np.flatnonzero(strong)
    order = np.argsort(s1[si], kind="stable")
    cs, cq = s1[si][order], gq[si][order]
    n_s1 = int(s1.max()) + 1 if len(s1) else 0
    bnd = np.searchsorted(cs, np.arange(n_s1 + 1))
    ts = s1[target].astype(np.int64)
    lo, lens = bnd[ts], bnd[ts + 1] - bnd[ts]
    owner = np.repeat(np.arange(len(target), dtype=np.int64), lens)
    within = np.arange(len(owner), dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
    other_q = cq[np.repeat(lo, lens) + within]
    tq = gq[target][owner]
    keep = other_q != tq
    owner, other_q, tq = owner[keep], other_q[keep], tq[keep]
    n_oth = np.bincount(owner, minlength=len(target)).astype(np.float32)
    out["oc_n"][target] = n_oth
    if len(owner) == 0:
        return out
    addr = q["addr_s"]
    sim = np.empty(len(owner), np.float32)
    for a in range(0, len(owner), 1_000_000):
        b = slice(a, a + 1_000_000)
        sim[b] = process.cpdist(addr.take(tq[b]).tolist(), addr.take(other_q[b]).tolist(),
                                scorer=fuzz.ratio, workers=-1, dtype=np.float32) / 100.0
    # arg-max claimant per target pair
    o = np.lexsort((-sim, owner))
    first = np.ones(len(o), bool)
    first[1:] = owner[o][1:] != owner[o][:-1]
    best = o[first]
    bo = owner[best]
    mx = np.full(len(target), -1, np.float32)
    mx[bo] = sim[best]
    eq = np.full(len(target), -1, np.float32)
    ta, tb = addr.take(tq[best]).to_numpy(object), addr.take(other_q[best]).to_numpy(object)
    eq[bo] = (ta == tb) & (ta != "")
    nm = np.full(len(target), -1, np.float32)
    core = q["core_s"]
    nm[bo] = process.cpdist(core.take(tq[best]).tolist(), core.take(other_q[best]).tolist(),
                            scorer=fuzz.token_sort_ratio, workers=-1, dtype=np.float32) / 100.0
    out["oc_addr_max"][target] = mx
    out["oc_addr_eq"][target] = eq
    out["oc_name_sim"][target] = nm
    return out


def _num_edit(a, b):
    """(one is the other with one digit deleted, #differing digits if same length,
    common prefix length, common suffix length)"""
    if not a or not b:
        return -1, -1, -1, -1
    la, lb = len(a), len(b)
    dele = 0
    if abs(la - lb) == 1:
        lng, sht = (a, b) if la > lb else (b, a)
        dele = int(any(lng[:i] + lng[i + 1:] == sht for i in range(len(lng))))
    ndiff = sum(x != y for x, y in zip(a, b)) if la == lb else -1
    pre = 0
    for x, y in zip(a, b):
        if x != y:
            break
        pre += 1
    suf = 0
    for x, y in zip(reversed(a), reversed(b)):
        if x != y:
            break
        suf += 1
    return dele, ndiff, pre, suf


def number_edit(gq, s1, target, q, s):
    """q["num_i"] / s["num_i"]: first house number as int64 (-1 = none)."""
    out = {k: np.full(len(gq), -1, np.float32) for k in
           ("num_del1", "num_ndiff", "num_prefix", "num_suffix", "num_absdiff_log")}
    qi = q["num_i"][gq[target]]
    si = s["num_i"][s1[target]]
    res = np.array([_num_edit(str(a) if a >= 0 else "", str(b) if b >= 0 else "") for a, b in zip(qi, si)],
                   np.float32).reshape(-1, 4)
    for j, k in enumerate(("num_del1", "num_ndiff", "num_prefix", "num_suffix")):
        out[k][target] = res[:, j]
    ok = (qi >= 0) & (si >= 0)
    out["num_absdiff_log"][target] = np.where(ok, np.log1p(np.abs(qi - si).astype(np.float64)), -1)
    return out


def first_number(addr: pd.Series) -> np.ndarray:
    """First digit run of each canonical address as int64 (-1 = none / too long)."""
    d = addr.astype("str").str.extract(r"(\d+)", expand=False)
    d = d.where(d.str.len() <= 15)
    return pd.to_numeric(d, errors="coerce").fillna(-1).to_numpy(np.int64)


def token_csr(tok_path, chan_ids):
    """Name (0) / address (1) word tokens of a part from its _tok.npz."""
    z = np.load(tok_path)
    indptr, cols, chan = z["indptr"], z["cols"], z["chan"]
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    m = (chan == chan_ids[0]) | (chan == chan_ids[1])
    cnt = np.bincount(rows[m], minlength=len(indptr) - 1)
    ptr = np.zeros(len(indptr), np.int64)
    np.cumsum(cnt, out=ptr[1:])
    return ptr, cols[m].astype(np.int64), (chan[m] == chan_ids[1]).astype(np.int8)


def concat_csr(parts):
    ptrs, toks, chs, off = [np.zeros(1, np.int64)], [], [], 0
    for ptr, tok, ch in parts:
        ptrs.append(ptr[1:] + off)
        off += len(tok)
        toks.append(tok)
        chs.append(ch)
    return np.concatenate(ptrs), np.concatenate(toks), np.concatenate(chs)


def _count_by(key, w):
    u, inv = np.unique(key, return_inverse=True)
    return np.bincount(inv, weights=w.astype(np.float64), minlength=len(u))[inv].astype(np.float32)


def context_features(gq, s1, p1, q_rank, strong, q, s, idf):
    s1 = s1.astype(np.int64)
    conf = (q_rank == 0) & (p1 >= CONF)
    target = np.flatnonzero(p1 < TARGET_MAX_P1)
    F = {}
    F.update(deviation_support(gq, s1, conf, target, q, s, idf))
    F.update(copy_of_copy(gq, s1, strong, target, q))
    F.update(number_edit(gq, s1, target, q, s))
    # siblings: same core name + first house number
    k1 = q["k1"][gq]
    st = strong.astype(np.float32)
    has = k1 != 0
    same = _count_by(s1 << 32 | k1, strong) - st
    anyk = _count_by(k1, strong) - st
    F["sib_same_s1"] = np.where(has, same, -1)
    F["sib_other_s1"] = np.where(has, anyk - same, -1)
    # empty-address context
    qna = q["noaddr"][gq]
    F["q_no_addr"] = qna.astype(np.float32)
    F["s_n_strong_noaddr"] = _count_by(s1, strong & qna) - st * qna
    F["q_n_samecore_live"] = _count_by(gq, (q["core"][gq] == s["core"][s1]) & (q["core"][gq] != 0))
    return F
