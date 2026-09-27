# Business Entity Resolution — Amazon ML Challenge 2026 (team caffeinatedXcoders)

For every Source-1 (S1) entity, the pipeline finds the Source-2/3 (S2/S3) records of the same business.

## Result

**This solution scores 0.985 out of 1 (macro F0.5) and ranks 494 out of 5,790 teams.**

The final submission is **v8**. Its out-of-fold macro F0.5 is 0.9899, measured on all 2.2M train S1 entities.

It uses only the provided data: no external lookups, geocoding or external datasets. The models are:
- XGBoost classifiers (Apache-2.0), trained here.
- Two pretrained multilingual text models, fine-tuned here as cross-encoders:
  - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 118M parameters)
  - `xlm-roberta-base` (MIT, 278M parameters)
  - Both are downloaded from Hugging Face on first use.

## Setup
```bash
pip install torch==2.14.0+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
Place the provided data under `dataset/`:
- `dataset/train/`
- `dataset/test/`
- `dataset/utils/validate_submission.py`

`predict.py` runs the validator automatically.

## Reproduce end to end
```bash
python src/run_pipeline.py v8
```
or step by step, from this folder:
```bash
python src/translit.py                 # Indic-script -> Latin word dictionary (models/indic_dict.json)
python src/prepare.py train            # normalise + hash blocking tokens
python src/prepare.py test
python src/gt.py                       # align ground truth with prepared rows
python src/train.py                    # blocking, 5-fold stage 1, CE1 (MiniLM) + OOF scores, stage 2
python src/predict.py --tag v8 --skip-prepare     # test: blocking, stage-1 + CE1 scores (interim output)
python src/ce2_export.py               # CE2 (xlm-roberta) kit -> work/ce2_kit/
cd work/ce2_kit && python ce2_kit.py all --train-minutes 35 --score-minutes 80 && cd ../..
                                       # any CUDA GPU; can be copied to another machine
python src/ce2_import.py               # CE2 scores -> pipeline
python src/train.py --skip-stage1 --skip-ce       # final stage 2 with CE1 + CE2 -> OOF F0.5
python src/predict.py --tag v8 --skip-prepare --skip-block --skip-score --skip-ce --em
```
The last command writes `output/matching_results_v8.tsv` and `output/candidate_pairs_v8.tsv`, then runs the official validator, which must print PASS.

**Reproduction notes:**
- For v8, CE1 was trained on hard pairs from the previous blocking version, using the same S1 folds.
- The CE2 kit ran on a second machine (RTX 3050 Laptop, 4 GB). A fresh run as above trains both on the current version's pairs.

**Hardware and time:**
- About 12 h in total on an 8-core CPU with 12 GB of RAM and a GTX 1650.
- About 3 h for CE2 on the RTX 3050.
- Intermediate files go to `work/` (about 25 GB).

**Environment switches:**
- `ER_WORK=<dir>`: work folder.
- `ER_JOBS=<n>`: number of worker processes.
- `ER_CE=0`: turns off the cross-encoder features.
- `ER_CE_KEYS=ce`: uses only CE1.
- `ER_CONTEXT=0`: turns off the cross-record features.
- `ER_XGB_DEVICE=cpu`: runs XGBoost on the CPU.

## Pipeline
| Stage | File (`src/`) | What it does |
|---|---|---|
| Transliteration | `translit.py` | Indic-script → Latin word dictionary learned from aligned train pairs. Falls back to romanization from Unicode character names. |
| Prepare | `prepare.py`, `text_norm.py` | Accent folding, leetspeak repair, legal forms, address canonicalization. Hashed blocking tokens in 12 channels, including house number × name word (`k`), house number × address word (`m`) and phonetic skeletons (`f`). |
| Blocking | `blocking.py` | Each S2/S3 record queries an IDF-weighted sparse index of S1. Adaptive depth: the best 8 candidates, plus any scoring at least 0.55 × the best, up to 100. Recall is 98.9% at about 10 candidates per record. |
| Stage 1 | `features.py`, `pipeline.py`, `train.py` | About 94 pair features. 5-fold XGBoost, cross-fitted by S1 entity, which gives out-of-fold probabilities. |
| Cross-encoders | `cross_encoder.py`, `ce2_export.py`, `ce2_kit.py`, `ce2_import.py` | Both raw records read jointly, on the hard pairs. CE1 is MiniLM, CE2 is xlm-roberta-base. Each is trained 2-fold by S1 fold. |
| Stage 2 | `stage2.py`, `context.py` | A collective XGBoost model (depth 8, 2,000 rounds) using competition features, consensus features, context from other confident copies, and both cross-encoder scores. |
| Decision | `stage2.py` | Each S2/S3 record goes to at most one S1. The per-S1 link set maximizes the expected F0.5 (Monte-Carlo). On test, a per-country EM label-shift correction is applied first. |
| Output | `predict.py` | Writes both TSVs (candidates = exactly the scored pairs) and runs the official validator. |

**Diagnostics:**
- `python src/evaluate_blocking.py 4 K_MIN=8` measures blocking recall against the number of pairs.
- `python src/analyze_errors.py` reports the blocking ceiling and the out-of-fold loss by cause and by segment.

## Results
| Version | Out-of-fold F0.5 (train, 2.2M S1) | Public leaderboard |
|---|---|---|
| v5 | 0.9731 | 0.962 |
| v6: transliteration, adaptive blocking | 0.9850 | 0.976 |
| v7a: new blocking channels, context features, MC decision | 0.9872 | – |
| v7: v7a + MiniLM cross-encoder | 0.9892 | 0.982 |
| v7b: v7 + tuned stage 2 + EM label shift | 0.9894 | – |
| **v8: v7b + xlm-roberta cross-encoder (final)** | **0.9899** | **0.985 (rank 494 / 5,790 teams)** |

To build the submission zip, run this in the project repo: `python make_submission.py v8`.
