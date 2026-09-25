# Business Entity Resolution — Amazon ML Challenge

Local, multi-core pipeline (tested on an 8-core / 12 GB Windows machine).
No external data, APIs or pretrained models are used; the only model is an
XGBoost classifier (Apache-2.0) trained on the provided training data.

## Setup
```bash
pip install -r requirements.txt
```
Place the data under `dataset/train/` and `dataset/test/` as provided.

## Reproduce end to end
```bash
python src/prepare.py train      # normalise + hash tokens          (~5 min)
python src/gt.py                 # align ground truth to prepared rows
python src/train.py              # blocking, training, validation   (~40 min, XGBoost on GPU if available)
python src/predict.py            # test: prepare, block, score, write + validate (~85 min)
```
`predict.py` writes `output/matching_results_v2.tsv` and `output/candidate_pairs_v2.tsv`
and then runs `dataset/utils/validate_submission.py` on them (must print PASS).
Optional: `--gpu-block` runs blocking on a CUDA GPU via CuPy (identical output).

## Results
| | F0.5 |
|---|---|
| Validation (held-out 20% of train Source-1 entities) | 0.957 |
| Public leaderboard | 0.948 |
`run_pipeline.py` runs all of the above and builds the submission zip.

Intermediate artefacts go to `work/` (safe to delete; ~15 GB at peak).
Parallelism is controlled by `N_JOBS` in `src/config.py`.

## Pipeline
| Stage | File | What it does |
|---|---|---|
| Prepare | `src/prepare.py`, `src/text_norm.py` | Unicode folding, leetspeak repair, legal-suffix stripping, address canonicalisation (street/state abbreviations, unit markers, leading zeros); emits hashed blocking tokens per record. |
| Blocking | `src/blocking.py` | Each Source-2/3 record queries a sparse IDF-weighted index of Source-1 (sparse matmul, memory-mapped index shared by 8 workers, 2k-row sub-batches); keeps the top-10 Source-1 candidates. |
| Features | `src/features.py` | rapidfuzz similarities (vectorised `cpdist`), house-number logic, IDF-weighted token overlap per channel, blocking-rank context, Source-1 popularity. |
| Model | `src/train.py` | XGBoost binary classifier; validation on held-out Source-1 entities; threshold tuned for macro F0.5. |
| Assignment | `src/pipeline.py` | Every Source-2/3 record is linked to at most one Source-1 entity (its highest-probability candidate) when prob ≥ threshold. |
| Output | `src/predict.py` | Writes `output/matching_results_v2.tsv` and `output/candidate_pairs_v2.tsv` (exactly the pairs scored by the model), then runs the official validator. |

Quick blocking diagnostics: `python src/evaluate_blocking.py 1 MAX_DF_S1=2000`.
