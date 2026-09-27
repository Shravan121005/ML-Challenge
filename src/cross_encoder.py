"""Multilingual cross-encoder for hard candidate pairs.

A small transformer reads both RAW records jointly
    [CLS] name | address (Source 2/3) [SEP] name | address (Source 1) [SEP]
and predicts whether they are the same business. It sees what hand-made
features cannot: word-level rebrands, which digits changed, script and
spelling variants, French / Hindi / English word correspondences.

Backbone: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
(Apache-2.0, 118M parameters) with a fresh 1-logit classification head.
Only "routed" pairs (stage-1 probability in [ROUTE_LO, ROUTE_HI]) are scored;
the score becomes a stage-2 feature (missing for other pairs).

Training is 2-fold by Source-1 fold (folds 0-2 vs 3-4), so every train pair
gets an out-of-fold score; each test pair is scored by one of the two models.
"""
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv

from config import MODELS, WORK, data_path

BACKBONE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_LEN = 96
ROUTE_LO, ROUTE_HI = 0.02, 0.98
CE_FOLDS = ((0, 1, 2), (3, 4))           # train on one group, score the other


def _read_texts(split, src, rows):
    """'name | address' of the given raw-file rows of one source (file order = part order)."""
    t = pv.read_csv(data_path(split, src), parse_options=pv.ParseOptions(delimiter="	", quote_char=False),
                    convert_options=pv.ConvertOptions(include_columns=["entity_id", "business_name",
                                                                       "business_address"],
                                                      column_types={"business_name": pa.string(),
                                                                    "business_address": pa.string()}))
    sub = t.take(pa.array(rows))
    del t
    txt = pc.binary_join_element_wise(pc.fill_null(sub["business_name"], ""),
                                      pc.fill_null(sub["business_address"], ""), " | ")
    return txt.to_pylist(), sub["entity_id"].to_pylist()


def pair_texts(split, gq, s1, check=True):
    """Texts for pairs (global query index, S1 index), reading one raw file at a time."""
    import blocking
    import pipeline
    sizes = [(src, sum(len(pd.read_parquet(p, columns=["entity_id"])) for p in blocking.part_files(split, src)))
             for src in pipeline.SOURCES]
    q_txt = np.empty(len(gq), object)
    off = 0
    for src, n in sizes:
        m = (gq >= off) & (gq < off + n)
        if m.any():
            uq, inv = np.unique(gq[m] - off, return_inverse=True)
            txt, ids = _read_texts(split, src, uq)
            q_txt[np.flatnonzero(m)] = np.asarray(txt, object)[inv]
            if check:                                # raw row order must equal prepared part order
                e = pd.concat([pd.read_parquet(p, columns=["entity_id"]) for p in blocking.part_files(split, src)],
                              ignore_index=True)["entity_id"].to_numpy(object)
                assert (e[uq] == np.asarray(ids, object)).all(), f"row order mismatch in {src}"
        off += n
    us, inv = np.unique(s1, return_inverse=True)
    txt, _ = _read_texts(split, "source1", us)
    s_txt = np.asarray(txt, object)[inv]
    return q_txt.tolist(), s_txt.tolist()


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _encode(tok, a, b):
    return tok(a, b, truncation="longest_first", max_length=MAX_LEN, padding=True, return_tensors="pt")


def train_model(text_q, text_s, y, out_dir, epochs=1, bs=32, lr=4e-5, seed=0, log_every=2000, ckpt_every=1000):
    """Fine-tunes the backbone as a 1-logit pair classifier. Checkpoints every
    ckpt_every steps to <out_dir>.ckpt; a rerun with the same inputs resumes there
    (the batch order is seeded), so a crash - e.g. the GPU driver failing when
    system RAM runs out - does not lose the run."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    if os.path.exists(os.path.join(out_dir, "config.json")):
        print(f"[ce] {out_dir} already trained", flush=True)
        return out_dir
    torch.manual_seed(seed)
    dev = _device()
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForSequenceClassification.from_pretrained(BACKBONE, num_labels=1).to(dev)
    # 96M of the 118M parameters are the 250k-token multilingual embedding table: freeze it
    # (no gradients / optimizer state) so training fits the 4 GB GPU; all 12 layers still train.
    model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.01)
    n = len(y)
    steps = epochs * ((n + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    ckpt = out_dir.rstrip("/\\") + ".ckpt"
    done = 0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        done = st["step"]
        print(f"[ce] resuming {out_dir} at step {done}/{steps}", flush=True)
    lossf = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    model.train()
    t0, step, run = time.time(), 0, 0.0
    lens = np.fromiter((len(a) + len(b) for a, b in zip(text_q, text_s)), np.int32, n)
    for _ in range(epochs):
        # length-bucketed batches (less padding), in random order
        order = rng.permutation(n)
        mega = 50 * bs
        batches = []
        for a in range(0, n, mega):
            chunk = order[a:a + mega]
            chunk = chunk[np.argsort(lens[chunk], kind="stable")]
            batches += [chunk[b:b + bs] for b in range(0, len(chunk), bs)]
        for bi in rng.permutation(len(batches)):
            step += 1
            if step <= done:
                continue
            idx = batches[bi]
            enc = _encode(tok, [text_q[i] for i in idx], [text_s[i] for i in idx]).to(dev)
            logit = model(**enc).logits.squeeze(-1)          # fp32: the GTX 1650 has no tensor cores,
            loss = lossf(logit, torch.as_tensor(y[idx], dtype=torch.float32, device=dev))  # fp16 is 5x slower
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run = 0.98 * run + 0.02 * loss.item() if run else loss.item()
            if step % log_every == 0:
                print(f"[ce] step {step}/{steps} loss {run:.4f} ({(time.time() - t0) / (step - done) * 1000:.0f} "
                      f"ms/step)", flush=True)
            if step % ckpt_every == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step}, ckpt + ".tmp")
                os.replace(ckpt + ".tmp", ckpt)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    del model, opt
    torch.cuda.empty_cache()           # cached blocks would push the next model past 4 GB (Windows then spills to RAM)
    return out_dir


def score(model_dir, text_q, text_s, bs=128):
    """Match probability for each pair; pairs are length-sorted to minimise padding."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval()
    lens = np.fromiter((len(a) + len(b) for a, b in zip(text_q, text_s)), np.int32, len(text_q))
    order = np.argsort(lens, kind="stable")
    out = np.empty(len(order), np.float32)
    with torch.inference_mode():
        for a in range(0, len(order), bs):
            idx = order[a:a + bs]
            enc = _encode(tok, [text_q[i] for i in idx], [text_s[i] for i in idx]).to(dev)
            out[idx] = torch.sigmoid(model(**enc).logits.squeeze(-1)).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out


def model_dir(k):
    return os.path.join(MODELS, f"ce_f{k}")


N_TRAIN = int(os.environ.get("ER_CE_TRAIN", 400_000))     # routed training pairs per CE model


def routed_table(split):
    """Routed pairs of a split: (part id, row in part, global query, S1, p1)."""
    import pipeline
    out, off = [], 0
    for i, (p, _) in enumerate(pipeline.query_parts(split)):
        z = np.load(p.replace(".parquet", "_cand.npz"))
        p1 = np.load(p.replace(".parquet", "_prob.npy"))
        r = np.flatnonzero((p1 >= ROUTE_LO) & (p1 <= ROUTE_HI))
        out.append((np.full(len(r), i, np.int32), r, z["q"][r].astype(np.int64) + off, z["s1"][r].astype(np.int64),
                    p1[r]))
        off += len(np.load(p.replace(".parquet", "_tok.npz"))["indptr"]) - 1
    return [np.concatenate(x) for x in zip(*out)]


def _true_train():
    import pipeline
    return np.concatenate([np.load(p.replace(".parquet", "_true.npy")) for p, _ in pipeline.query_parts("train")])


def train_ce(s1_fold, seed=0):
    """Two CE models, one per S1-fold group, each on up to N_TRAIN routed pairs of its group."""
    t0 = time.time()
    _, _, gq, s1, _ = routed_table("train")
    true = _true_train()
    y = (s1 == true[gq]).astype(np.float32)
    qt = true[gq]
    qfold = np.where(qt >= 0, s1_fold[np.maximum(qt, 0)], -1)
    rng = np.random.default_rng(seed)
    print(f"[ce] routed train pairs {len(y):,} ({y.mean():.1%} positive)", flush=True)
    for g, folds in enumerate(CE_FOLDS):
        m = np.isin(s1_fold[s1], folds) & (np.isin(qfold, folds) | (qfold < 0))
        idx = rng.choice(np.flatnonzero(m), min(N_TRAIN, int(m.sum())), replace=False)
        if os.path.exists(os.path.join(model_dir(g), "config.json")):
            continue                                              # trained in an earlier attempt
        qa, sa = pair_texts("train", gq[idx], s1[idx])
        train_model(qa, sa, y[idx], model_dir(g), seed=seed + g)
        del qa, sa
        print(f"[ce] model {g} trained on {len(idx):,} pairs ({(time.time() - t0) / 60:.0f} min)", flush=True)


def score_split(split, s1_fold=None, chunk=1_000_000):
    """Writes <part>_ce.npy (NaN = not routed). Train: each pair scored by the CE
    model that did not see its S1 fold. Test: one model per pair (S1 parity)."""
    import pipeline
    t0 = time.time()
    part, row, gq, s1, _ = routed_table(split)
    ce = np.zeros(len(gq), np.float32)
    if s1_fold is not None:
        grp = np.isin(s1_fold[s1], CE_FOLDS[1]).astype(np.int8)       # 0 or 1
        jobs = [(1 - g, np.flatnonzero(grp == g)) for g in (0, 1)]
    else:
        # test: like train, every pair gets ONE model's score (chosen by S1 parity), so the
        # score distribution stage 2 sees matches training; also halves the GPU time
        jobs = [(g, np.flatnonzero(s1 % 2 == g)) for g in (0, 1)]
    for g, sel in jobs:
        for a in range(0, len(sel), chunk):
            s = sel[a:a + chunk]
            qa, sa = pair_texts(split, gq[s], s1[s], check=False)
            ce[s] = score(model_dir(g), qa, sa)
        print(f"[ce] {split}: model {g} scored {len(sel):,} pairs ({(time.time() - t0) / 60:.0f} min)", flush=True)
    for i, (p, _) in enumerate(pipeline.query_parts(split)):
        n = len(np.load(p.replace(".parquet", "_prob.npy"), mmap_mode="r"))
        arr = np.full(n, np.nan, np.float32)
        m = part == i
        arr[row[m]] = ce[m]
        np.save(p.replace(".parquet", "_ce.npy"), arr)
