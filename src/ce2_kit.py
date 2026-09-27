"""Stage 3b (part 2): xlm-roberta cross-encoder kit (any CUDA machine; no project code needed).

Copy <WORK>/ce2_kit/ (written by src/ce2_export.py) to the GPU machine and run inside it:
  python ce2_kit.py all --train-minutes 35 --score-minutes 80     (the settings used for v8)
      1. benchmark speed
      2. train model 0 on grp==0 pairs, model 1 on grp==1 pairs (size fitted to the time budget)
      3. score kit_score.parquet, most uncertain pairs first, until the time budget is used
         -> ce2_scores.npy (NaN = not scored), saved after every chunk
  python ce2_kit.py score --score-minutes 75    (resume / redo scoring only)
Copy ce2_scores.npy back into <WORK>/ce2_kit/ and run src/ce2_import.py.
For v8 (RTX 3050 Laptop, 4 GB): ~193 pairs/s training (299k pairs per model),
~1,010 pairs/s scoring (4.9M of 7.6M pairs, prio <= 4.19).

Backbone: xlm-roberta-base (MIT, 278M params). fp16 mixed precision (tensor cores).
Requires: torch (CUDA), transformers, pandas, pyarrow, numpy.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_LEN = 96
DEV = torch.device("cuda")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(os.path.join(HERE, "ce2_kit_log.txt"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def enc(tok, a, b):
    return tok(a, b, truncation="longest_first", max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEV)


def new_model(name):
    m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1).to(DEV)
    m.base_model.embeddings.word_embeddings.weight.requires_grad_(False)   # 250k-token table: frozen
    return m


def batches(lens, bs, rng):
    order = rng.permutation(len(lens))
    out = []
    for a in range(0, len(order), 50 * bs):                                 # length-bucketed batches
        ch = order[a:a + 50 * bs]
        ch = ch[np.argsort(lens[ch], kind="stable")]
        out += [ch[b:b + bs] for b in range(0, len(ch), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def train(name, tq, ts, y, out_dir, bs=32, lr=2e-5, seed=0):
    if os.path.exists(os.path.join(out_dir, "config.json")):
        log(f"{out_dir} already trained")
        return
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = new_model(name)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    lens = np.fromiter((len(a) + len(b) for a, b in zip(tq, ts)), np.int32, len(tq))
    bl = batches(lens, bs, rng)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * len(bl)), len(bl))
    scaler = torch.amp.GradScaler("cuda")
    lossf = torch.nn.BCEWithLogitsLoss()
    ckpt = out_dir + ".ckpt"
    done = 0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=DEV, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); done = st["step"]
        log(f"resuming {out_dir} at step {done}")
    model.train()
    t0, run = time.time(), 0.0
    for step, idx in enumerate(bl, 1):
        if step <= done:
            continue
        e = enc(tok, [tq[i] for i in idx], [ts[i] for i in idx])
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(**e).logits.squeeze(-1)
        loss = lossf(logit.float(), torch.as_tensor(y[idx], dtype=torch.float32, device=DEV))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if run else loss.item()
        if step % 500 == 0:
            log(f"{os.path.basename(out_dir)} step {step}/{len(bl)} loss {run:.4f} "
                f"({(step - done) * bs / (time.time() - t0):.0f} pairs/s)")
        if step % 2000 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    del model, opt
    torch.cuda.empty_cache()
    log(f"trained {out_dir} on {len(y):,} pairs")


def bench(name, df, n_bench=3200):
    tok = AutoTokenizer.from_pretrained(name)
    model = new_model(name)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    sub = df.sample(min(len(df), 2 * n_bench), random_state=0)
    tq, ts, y = sub.text_q.tolist(), sub.text_s.tolist(), sub.label.to_numpy()
    for warm in (True, False):
        torch.cuda.synchronize(); t0 = time.time()
        n = min(640, n_bench) if warm else n_bench
        for a in range(0, n, 32):
            e = enc(tok, tq[a:a + 32], ts[a:a + 32])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(**e).logits.squeeze(-1).float(), torch.as_tensor(y[a:a + 32], dtype=torch.float32, device=DEV))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
    tr = n / (time.time() - t0)
    model.eval().half()
    with torch.inference_mode():
        torch.cuda.synchronize(); t0 = time.time()
        for a in range(0, len(tq), 256):
            model(**enc(tok, tq[a:a + 256], ts[a:a + 256]))
        torch.cuda.synchronize()
    sc = len(tq) / (time.time() - t0)
    del model, opt
    torch.cuda.empty_cache()
    log(f"benchmark {name}: train {tr:.0f} pairs/s, score {sc:.0f} pairs/s, "
        f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    return tr, sc


def score(minutes, chunk=50_000):
    df = pd.read_parquet(os.path.join(HERE, "kit_score.parquet"))
    out_path = os.path.join(HERE, "ce2_scores.npy")
    out = np.load(out_path) if os.path.exists(out_path) else np.full(len(df), np.nan, np.float32)
    toks = [AutoTokenizer.from_pretrained(os.path.join(HERE, f"ce2_m{g}")) for g in (0, 1)]
    models = [AutoModelForSequenceClassification.from_pretrained(os.path.join(HERE, f"ce2_m{g}")).to(DEV).half().eval()
              for g in (0, 1)]
    order = np.argsort(df["prio"].to_numpy(), kind="stable")                 # most uncertain first
    order = order[np.isnan(out[order])]
    tq, ts, mdl = df["text_q"].to_numpy(object), df["text_s"].to_numpy(object), df["model"].to_numpy()
    t0 = time.time()
    with torch.inference_mode():
        for a in range(0, len(order), chunk):
            if time.time() - t0 > minutes * 60:
                log("score time budget used")
                break
            ids = order[a:a + chunk]
            for g in (0, 1):
                sel = ids[mdl[ids] == g]
                lens = np.fromiter((len(tq[i]) + len(ts[i]) for i in sel), np.int32, len(sel))
                sel = sel[np.argsort(lens, kind="stable")]
                for b in range(0, len(sel), 256):
                    s = sel[b:b + 256]
                    lo = models[g](**enc(toks[g], tq[s].tolist(), ts[s].tolist())).logits.squeeze(-1).float()
                    out[s] = torch.sigmoid(lo).cpu().numpy()
            np.save(out_path + ".tmp.npy", out)
            os.replace(out_path + ".tmp.npy", out_path)
            done = np.isfinite(out).sum()
            log(f"scored {done:,}/{len(df):,} pairs (prio <= {df['prio'].iat[ids[-1]]:.2f}) "
                f"{done / max(time.time() - t0, 1):.0f} pairs/s")
    log(f"scoring finished: {np.isfinite(out).sum():,} of {len(df):,} pairs scored -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["all", "bench", "score"])
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--train-minutes", type=float, default=30, help="per model")
    ap.add_argument("--score-minutes", type=float, default=75)
    ap.add_argument("--bench-n", type=int, default=3200)
    args = ap.parse_args()
    log(f"GPU: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
    if args.mode in ("all", "bench"):
        df = pd.read_parquet(os.path.join(HERE, "kit_train.parquet"))
        tr_speed, _ = bench(args.model, df, args.bench_n)
        if args.mode == "bench":
            return
        for g in (0, 1):
            d = df[df.grp == g]
            n = int(min(len(d), tr_speed * 0.9 * args.train_minutes * 60))
            d = d.iloc[:n]
            log(f"model {g}: training on {n:,} pairs (~{n / tr_speed / 60:.0f} min)")
            train(args.model, d.text_q.tolist(), d.text_s.tolist(), d.label.to_numpy(), os.path.join(HERE, f"ce2_m{g}"),
                  seed=g)
        del df
    score(args.score_minutes)


if __name__ == "__main__":
    main()
