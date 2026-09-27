# Project context: Amazon ML Challenge 2026, Business Entity Resolution

Handoff notes so work can resume without the chat history. Last updated 2026-09-27 ~01:10 IST.

## Goal and status
- **FINAL (2026-09-27): v8 scored 0.985 on the leaderboard and ranked 494 of 5,790 teams.** The submission zip is `caffeinatedXcoders_submission.zip`, built with `make_submission.py`, and passed the validator. The intermediate `work/` folder was deleted after submission; `src/run_pipeline.py` regenerates it.
- Task: for each test Source-1 (S1) entity, list matching Source-2/3 (S2/S3) records. Metric: macro F0.5 per S1 (singletons score 1.0 if predicted empty, else 0).
- **Best leaderboard so far: v6 = 0.976** (v2 0.948, v3 0.957, v5 0.962). Leader: ~0.989. User's target: **≥ 0.98**.
- Plans: `future implementation.md` (mine) and `Implementation_Plan_F05_Target_0.993.md` (the user's revision).
  - The user's target: out-of-fold ≥ 0.993, so that the leaderboard reaches ≥ 0.989.
  - The user approved building v7 ("v7 should be best"), within the rules.
  - Rules checked in the problem statement: pretrained models are allowed if MIT/Apache-2.0 and ≤ 8B parameters. No external data or geography lookups. No self-training on test labels.
- **v7 roadmap, in progress since 2026-09-27 02:15:**
  1. Cleanup is done. v5 was removed, and v6 is kept (outputs, `models/v6/`, and a source snapshot in `models/v6/src/`).
  2. v7 runs in `work/v7`, selected with the environment variable `ER_WORK=<abs path>/work/v7`. The v6 artefacts in `work/` stay available for experiments.
  3. Blocking gets new channels `k` (house number × name word), `m` (house number × address word) and `f` (phonetic skeleton). Test them with `src/evaluate_blocking.py` using `W_k=0` and similar switches. The v6 blocking ceiling on train is B = 0.9952.
  4. Stage 2 gets context features from `src/context.py`: deviation support from other confident copies, copy-of-copy decoys, siblings, number edits, and empty-address context. Switch them off with `ER_CONTEXT=0`.
  5. A cross-encoder (`src/cross_encoder.py`, paraphrase-multilingual-MiniLM-L12-v2, Apache-2.0) scores routed pairs with 0.01 ≤ p1 ≤ 0.995. It is trained 2-fold by S1 fold and feeds stage 2. Switch it off with `ER_CE=0`; use `--skip-ce` to reuse existing models.
  6. The decision rule `stage2.mc_expected_f_assignment` computes the true expected F0.5 by sampling, for contested S1s only.
  7. `src/analyze_errors.py` is rewritten to report B, the actual score, B−F, and loss by cause and segment.
- Torch 2.14+cu126 and transformers 5.17 are installed. The backbone is in the HuggingFace cache.
- **Measured so far on 2026-09-27:**
  - **Blocking**, 2M train queries:

    | Setting | Recall | Pairs/query |
    |---|---|---|
    | v6 | 0.98475 | 10.04 |
    | + k, m, f channels | 0.98739 | 7.66 |
    | + K_MIN = 8 | **0.98863** (with address: 0.99369) | 10.35 |

    Chosen: K_MIN = 8, RATIO = 0.55.
  - **Decision rule on v6 OOF:** Monte-Carlo expected-F scores 0.98508, against 0.98496 for the plug-in rule.
  - **Cross-encoder pilot** on v6 fold-4 hard pairs, training on only 60k pairs:

    | | Log loss |
    |---|---|
    | p2 alone | 0.1518 |
    | Linear stack of p2, cross-encoder and p1 | 0.1469 (−3.2%) |

  - **GTX 1650 facts:**
    - fp16 is 5× slower than fp32, because there are no tensor cores. Use fp32.
    - Freeze the 250k-token embedding table.
    - Use batch 32 for training.
    - Call `empty_cache()` between models. Otherwise Windows spills GPU memory into RAM and the process grows to 10 GB.
    - Speed is about 83 pairs/s for training and about 280 pairs/s for scoring.
- **Running since about 04:05:**
  - `work/v7/run_v7a.sh`: v7a without the cross-encoder. It logs to `work/v7/v7_log.txt` and writes `output/*_v7a.tsv` plus the validator result.
  - `work/v7/run_ce_train.sh`: trains the two cross-encoder models on v6 hard pairs (400k pairs each, band 0.02–0.98) into `models/ce_f0` and `models/ce_f1`. It logs to `work/v7/ce_train_log.txt`.
  - After both finish, `work/v7/run_v7ce.sh` does the cross-encoder scoring, stage-2 retraining and the final v7 prediction.
- XGBoost training falls back from GPU to CPU automatically (`config.xgb_train`) when the GPU is busy.
- **v7a train side done at 08:55: OOF F0.5 = 0.98717** (Monte-Carlo decision), against 0.98496 for v6.
  - Stage 1 alone scores 0.9839 (v6: 0.9819). Stage 2 at its best threshold scores 0.9870.
  - Blocking ceiling B = 0.99668 (v6: 0.99519).
  - Loss is 1.30 points: blocking miss 0.34, dropped (top choice) 0.33, dropped (other) 0.32, wrong links 0.27.
  - **S1s with an empty-address match** (14%) score 0.9515 and lose 0.69 points. All other S1s score 0.9929.
  - Oracle bounds: deciding empty-address records perfectly would give 0.99405. The part that is ambiguous, with the S1 name shared by 2 or more S1s (156k records), is worth 0.60 points and cannot be resolved.
  - Re-checked leakage: row order and IDs are unrelated to the true S1. Therefore **0.993 OOF is not reachable**; the practical ceiling is about 0.994 with everything else perfect.
- **Final v7 OOF F0.5 = 0.98920** (14:53). Stage 2 retrained with 74 features, 4 of them from the cross-encoder, on the CPU.
  - v7a was 0.98717 and v6 was 0.98496.
  - Cross-encoder features rank 6th and 7th in stage-2 importance.
  - Models are in `models/v7`.
  - v7a test outputs exist and passed the standard validator (`output/*_v7a.tsv`, simulated score 0.9839, with France unchanged at 0.9734).
  - The user has limited submissions and will upload only the final v7.
- **v7 was submitted and scored 0.982 on the leaderboard.** The simulated score was 0.9883, so the offset held.
- The user wants 0.9894 by midnight on 09-27. I told them it is unrealistic (under 5%) and that about 0.983–0.985 is achievable.
- **Tonight's plan: a stronger cross-encoder (CE2) on a friend's RTX 4050 laptop.**
  - Kit: `work/ce2_kit`, built by `work/v7/export_ce2_kit.py`. It holds 2.09M training pairs and 7.63M pairs to score, for the band 0.005 ≤ p1 ≤ 0.995.
  - The laptop runs `python ce_kit.py all --train-minutes 35 --score-minutes 80` with xlm-roberta-base, and returns `ce2_scores.npy` into `work/ce2_kit`.
  - Then run `work/v7/import_ce2.py`, which writes `<part>_ce2.npy`. Stage 2 reads both `_ce.npy` and `_ce2.npy` (`CE_KEYS`). Then retrain stage 2 (`train.py --skip-stage1 --skip-ce`) and predict with `--skip-*` and the tag `v8`.
  - `work/v7/stage2_tune.py` checks whether stage 2 needs more rounds or depth.
- **v8 done at 22:18: OOF F0.5 = 0.98988.** Both validators PASS.
  - Output: `output/*_v8.tsv`. Models: `models/v8`.
  - Simulated test F0.5 with EM: all 0.9905, US 0.9924, **France 0.9803** (v7: 0.9727), India 0.9923.
  - EM test priors: US 0.840, India 0.827, France 0.775.
  - v8 = CE1 (MiniLM) + CE2 (xlm-roberta, 4.9M of 7.6M band pairs scored on the laptop) + stage 2 at depth 8 with 2,000 rounds + EM + Monte-Carlo decision.
  - Expected leaderboard: about 0.984.
- v7b: OOF 0.98941, validator PASS, simulated 0.9888. It is a backup and was not uploaded.
- **Laptop run started 18:06.**
  - The laptop has an RTX 3050 with 4 GB, not a 4050.
  - Speeds with xlm-roberta-base in fp16: 158–193 pairs/s training, 713 pairs/s scoring, 3.3 GB GPU peak.
  - Each model trains on about 299k pairs in about 26 min. Scoring runs 80 min, which covers about 3.4M of the 7.6M pairs, most uncertain first.
  - Expected `ce2_scores.npy` around 20:25.
- **Session restart at about 18:15** killed the `run_v7b.sh` wrapper, but its `train.py` stage 2 (PID 20844) kept running.
  - After it exits, copy the models to `models/v7b` by hand.
  - Then run `ER_CE_KEYS=ce predict.py --tag v7b --skip-prepare --skip-block --skip-score --skip-ce --em` to produce the fallback.
- Stage-2 tuning on fold 0: depth 8 with 2,500 rounds reaches F0.5 0.98925, against 0.98909 for depth 7 with 600 rounds. Stage 2 now defaults to depth 8 with 2,000 rounds.
- The EM label-shift correction is validated on train (the prior estimate is exact) and gains about +0.02. On test it gives priors US 0.838, India 0.825, France 0.790, against 0.923 on train. It is enabled with `predict.py --em`.
- **Cleanup (17:30):** removed the v6 intermediates in `work/train` and `work/test`, the heavy analysis files, the v6 and v7a outputs and models, and old logs. Kept `work/v7`, `work/ce2_kit`, `models` (v7) and `output/*_v7.tsv`. The cross-encoder weights are git-ignored.
- **Memory lesson:** stage 2 with the context features commits about 18 GB. Running cross-encoder test scoring (5 GB commit) in parallel took the system to 35.2 of 36.2 GB, so the cross-encoder was killed and rerun alone afterwards.
- **Cross-encoder train scoring done at 10:34:** 1.88M routed v7 pairs, out-of-fold.
  - Log loss on those pairs: p1 0.2880, v7a p2 0.2074, cross-encoder alone 0.3177, **linear stack of p2, cross-encoder and p1: 0.1825 (−12%)**.
  - AUC: 0.9554 → 0.9645.
- **`work/v7/run_v7_final.sh` is running in the background.**
  - It waits for v7a to finish.
  - Then it runs cross-encoder test scoring on the GPU alongside stage-2 retraining with the cross-encoder on the CPU (`ER_XGB_DEVICE=cpu`).
  - Then it predicts v7 with `--skip-ce` and runs the validator. It logs to `work/v7/v7final_log.txt`.
- **Progress as of 06:45:**
  - **Cross-encoder models are done:** `models/ce_f0` (folds 0–2, 75 min) and `models/ce_f1` (folds 3–4, 142 min), 400k pairs each.
    - The first attempt crashed with a cuBLAS error when free RAM hit 46 MB during test preparation.
    - Training now checkpoints every 1000 steps and retries automatically.
  - **v7a blocking of train is done:** 114.7M pairs, 122 min.
  - v7a stage-1 training set: 11.68M rows, 94 features. Stage-1 training is running on the GPU.
  - Next steps:
    1. v7a stage-1 scoring, then stage 2, giving the OOF score.
    2. Then `ER_WORK=... python work/v7/score_ce.py train`, run alongside the v7a test phase.
    3. After v7a test scoring: `score_ce.py test`.
    4. Then `work/v7/run_v7ce.sh`, which passes `--skip-ce` and uses the pre-computed `_ce.npy` files.
- v6 analysis scripts are in `work/analysis_v6/`, including `ce_pilot.py`. Test stage-2 probabilities for v6 are in `work/test/stage2_pred.npz`.
- User's standing instructions:
  - No new full training run until research shows a plausible path to 0.98; implement all changes together.
  - New outputs never overwrite old ones: use a new tag (`_v6`, `_v7`…).
  - **Always run `dataset/utils/validate_submission.py` (plus `--check-ids`) before handing files over.**
  - Be honest about expected scores; never promise a leaderboard number.

## Machine
Windows 11, 8 cores, **11.8 GB RAM** (the tight constraint), GTX 1650 4 GB (XGBoost `device=cuda` for training only), 160 GB free disk. Python 3.12. `lightgbm` 4.7.0 and `cupy-cuda13x[ctk]` are installed (CuPy blocking is optional and was measured slower than 8 CPU workers).

## Pipeline (src/)
| File | Role |
|---|---|
| `translit.py` | Learns an Indic-script → Latin **word** dictionary (1,318 words) and **state-span** dictionary (16) from train pairs → `models/indic_dict.json`. Fallback romanization via Unicode names. |
| `text_norm.py` | Normalization; transliterates Indic text first; legal words, state/street abbreviations, leetspeak, initials (P.L.L.C.), variants (shri/sree→sri, centre→center), blocking tokens in 9 channels (n,c,a,b,s,p,d,g,h). `legal_signature()`. |
| `prepare.py` | Parallel chunks (250k rows) → `work/<split>/<src>/part_XXXX.parquet` + `_tok.npz`; `df.npy`. |
| `blocking.py` | Reverse blocking: S2/S3 queries vs IDF-weighted sparse S1 index (memmapped, transposed CSR). Caps: MAX_DF_S1=2000, n-grams 300. **Adaptive depth: K_MIN=5 + score ≥ 0.6×best, max TOP_K=100.** |
| `features.py` | ~85 pair features: rapidfuzz `cpdist`, house-number detail, IDF overlap per channel, unmatched rare-word IDF, legal-suffix, exact name, name-dup count, blocking context. |
| `pipeline.py` | Parallel stage_block / stage_score (5-fold OOF on train, mean of 5 models on test); workers shut down after each stage (a previous 5-hour memory stall came from idle workers). |
| `stage2.py` | Collective model over live pairs (p1 ≥ 0.003): query/S1 ranks and gaps, strong-claimant counts, number/name agreement, cluster similarity, legal agreement. `expected_f_assignment` (per-S1 expected-F0.5 decision). |
| `train.py` | 5-fold by S1: dump (5 parts/source × 30% of queries), 5 stage-1 XGBoost, OOF scoring, stage 2 → OOF F0.5, `models/config.json`, pickle. |
| `predict.py` | Test: prepare → block → score → stage 2 → write `output/*_<tag>.tsv` → validator. Flags `--skip-prepare --skip-block --skip-score --tag vN`. |
| `gt.py`, `evaluation.py`, `evaluate_blocking.py`, `analyze_errors.py` | GT alignment, exact metric, recall@K harness, error decomposition. |

Run order: `translit.py` → `prepare.py train` → `gt.py` → `train.py` → `predict.py --tag vN` (or `run_pipeline.py vN`). Full cycle is about 7–8 h on this machine.

## Versions
| Ver | Change | OOF F0.5 | LB |
|---|---|---|---|
| v2 | single XGB, fixed top-10 blocking | 0.957 (20% holdout) | 0.948 |
| v3 | n-grams, number/unmatched features, 5-fold, stage 2, expected-F | 0.9702 | 0.957 |
| v4 | + legal-suffix features in stage 2 | 0.9721 | not reported |
| v5 | + legal/exact-name in stage 1, more training data | **0.9731** | **0.962** |
| v6 | + Indic transliteration, adaptive blocking depth, state dictionary, spelling variants | **0.9850** (stage 1 alone 0.9819) | **0.976** |

The out-of-fold score has tracked the leaderboard with a steady gap of about 1.1 points.

v6 vs v5 on test (no labels):
- 12.6% of S1 rows got a different prediction: 209k IDs added, 71k removed. Empty rows went from 6.14% to 5.80%; train's singleton rate is 5.6%.
- 59% of the added IDs are Indic-script records, against an 8.7% base rate.
- Indic-script records matched: 45% in v5 → 58% in v6, now at parity with other records (57%). The transliteration fix works on test, so the remaining gap to 0.98 is mostly *not* Indic.

## Key findings (evidence-based)
1. Each S2/S3 record matches ≤ 1 S1, so assign each query to its best S1 (big precision lever).
2. Distractors: single near-copies with a nearby house number (171→172) or an extra word; genuine copies show digit typos and agree with each other.
3. Generic names repeat heavily ("tech consulting" ×42), and ~11% of records miss a field; these cause most of the remaining loss.
4. **Bug found and fixed in v6:** the regex `[^\w\s]` is ASCII-only in pyarrow, so **Indic-script names were blanked**.
   - This affects 7.3% of train and 8.7% of test S2/S3 records.
   - India S1 entities with such matches score 0.901 vs 0.978 for other India entities.
   - With transliteration: native-script recall@10 80% → 92%.
5. Adaptive blocking depth: recall 97.1% → 98.5% at the same ~10 candidates per query.
6. Tested and rejected (no gain): name×address conjunction tokens, address number-pair tokens, cluster-similarity features (+0.0003).
7. There is no ID or row-order leakage.
8. v6 analysis:
   - **France is 15% of test S1 but absent from train.** Its simulated score is 0.973, against 0.986 for US and 0.983 for India.
   - **Empty-address records with same-name S1s cost about 0.5–0.6 points, and look unfixable.**
   - Test has about 40% unmatched records, against 26% in train.
   - The simulated test score (about 0.978) matched the leaderboard (0.976).
   - Details are in `future implementation.md`.

## In progress / next
- Ensemble test (done 18:28): on held-out fold 0, XGB logloss 0.00660 / query-F 0.98876; LGB 0.00668 / 0.98911; mean 0.00643 / 0.98914.
  - Expected final gain +0.02–0.04 points, which is noise-level against +2 h of runtime and extra memory risk.
  - **Decision: not included in v6.**
- **v6 train side DONE 21:27: OOF F0.5 = 0.9850** (stage 1 alone 0.9819; v5 was 0.9731).
  - Blocking produced 103.3M pairs; stage 2 has 11.0M live pairs.
  - Predicted leaderboard ≈ 0.974–0.980 (the gap should shrink now that the native-script bug is fixed).
  - The test side (`predict.py --tag v6`) started automatically after training.
- **v6 test side DONE 00:55 on 09-27.** Blocking produced 109.3M test pairs.
  - Timings: block 81 min, score 104 min, total predict 201 min.
  - 5,715,045 matched IDs; 1,632,036 of 1,732,544 S1 entities have ≥ 1 match.
  - Validator PASS, and PASS with `--check-ids`. The ID check takes about 10 min and ~7.5 GB, so it pages.
  - Logs: `work/v6_log.txt` (train side), `work/predict_v6_log.txt` (test side).
- Next: the user uploads v6 and reports the leaderboard score. Then fill in `Documentation_template.md` and build the zip (`python run_pipeline.py v6 --zip-only`).
- If short of 0.98: Indic is now at parity (see above), so the unknown-Indic-word fallback idea has low expected value. Look instead at generic-name and near-copy distractor errors (`analyze_errors.py` on the v6 OOF).

## Files
- `output/`: v5 TSVs (0.962) and v6 TSVs (validated, leaderboard pending).
- `models/`: current (= v6) models plus `indic_dict.json`. `models/v5/` and `models/v6/` are preserved copies (v6 verified byte-identical to the root).
- `work/`: intermediates (gitignored); the train/test artifacts are v6.
- `friend.txt`: the user's saved implementation plan for a friend.
- `.gitignore` excludes `dataset/`, `work/`, `work_exp/`, `output/`, `*.zip`, `models/xgb_val.json`.

## Pitfalls
- PowerShell and bash heredocs mangle regex backslashes and Unicode. Write code with the Edit/Write tools or script files.
- Settings in the main process don't reach joblib workers; pass flags as arguments.
- `set()` order is randomized per process, so compare token *sets*.
- Keep scoring workers on CPU (`device=cpu`); 8 processes can't share the 4 GB GPU.
- Check long background jobs roughly hourly.
