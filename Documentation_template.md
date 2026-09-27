# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** caffeinatedXcoders
**Team Members:** Patel Taneesh (Team Leader), Shravankumar Shashikumar Jain, Kapil Arya, Parth Deshpande
**Submission Date:** 27 September 2026

---

## 1. Executive Summary

For every Source-1 (S1) entity we return the Source-2/3 (S2/S3) records that describe the same business. The pipeline has four steps:

1. **Reverse, IDF-weighted sparse blocking.** Every S2/S3 record queries an index of S1. There are 12 token channels, including house-number × word conjunctions and phonetic keys, and the candidate lists have adaptive depth.
2. **Stage 1.** A 94-feature XGBoost pair classifier.
3. **Two multilingual cross-encoders**, MiniLM and xlm-roberta-base, which read both raw records jointly on the hard pairs.
4. **Stage 2.** A collective XGBoost model that sees each pair in the context of all competing pairs and of the S1 entity's other confident copies. It is followed by an exact **expected-F0.5 set decision** with a **per-country label-shift correction** for the unseen French data.

Out-of-fold macro F0.5 on all 2.2M train S1 entities is **0.9899**. On the leaderboard it scores **0.985**, ranking **494th of 5,790 teams**.

---

## 2. Methodology

### 2.1 Problem Analysis

The exploratory analysis and error analysis found the following. All figures are on train unless stated.

**Scale and structure**
- There are 2.2M S1 and 10.3M S2/S3 train records, and 1.73M S1 and 9.97M S2/S3 test records.
- Every S2/S3 record matches **at most one** S1. An S1 entity has 3.46 matches on average, and 5.6% are singletons.
- 26% of train S2/S3 records match nothing. On test the model estimates about 40%, so test contains many more decoy records.

**Name noise**
- Legal-suffix changes, dropped words and added generic words ("Group", "Partners", "Service", "Groupe").
- Typos and leetspeak ("6eneral").
- DBA / "formerly" / "t/a" aliases, and domain-style names ("ubprivate.com").
- Transliteration into Indic scripts: 8.7% of test records have Devanagari, Tamil, Bengali, Kannada, Malayalam, Gujarati, Telugu or Odia names.

**Address noise**
- Street, state and unit abbreviations, and component reordering.
- Truncated Indian addresses ("115, Bombay, Mumbai, MH").
- House-number typos: digits dropped or garbled (1518 → 151).
- 3.3% of S2/S3 records have **no address at all**.

**Decoys**
- Decoys are near-copies of real records: the same address with one name word replaced, or a house number shifted by a few (111 → 120).
- They are often built from a noisy *copy*, so they share that copy's typos.

**Generic names**
- 48–54% of S1 names are shared by two or more S1 entities.
- For France the share is 51%, and the 200 most common words make up 67% of all name words.

**France**
- France appears only in test: 259k S1 entities, 15% of test.

### 2.2 Solution Strategy

**Approach Type:** Hybrid. The stages are:

1. Blocking.
2. Pairwise gradient boosting.
3. Transformer cross-encoders on the hard pairs.
4. A collective, context-aware re-scorer.
5. An expected-F0.5 set decision.

**Core Innovation:**

1. **Reverse sparse blocking** with house-number × name/address conjunction tokens and phonetic skeletons. It gives higher recall than the previous version while producing *fewer* candidates.
2. **Cross-record context features.** Stage 2 checks a record against the S1 entity's *other* confident copies. This covers alias support, copy-of-copy decoys, sibling records and house-number edit patterns.
3. **Two cross-encoders fed into stage 2 as features:**
   - `paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 118M parameters).
   - `xlm-roberta-base` (MIT, 278M parameters).
   - Both are trained 2-fold by S1 fold, so their train scores are out-of-fold.
4. **Monte-Carlo expected-F0.5 decision** per S1, with **EM label-shift correction per country**, including France, for test's higher decoy rate.

**Validation:**
- 5-fold cross-fitting grouped by S1 entity. A pair's fold is its S1's fold, and training also excludes records whose *true* S1 is in the held-out fold.
- The score is the exact competition metric, computed out-of-fold over all 2.2M train S1 entities, singletons included.

---

## 3. Candidate Generation (Blocking)

**Blocking keys used.** Records are first transliterated to Latin script with a word dictionary learned from train pairs. They are then normalized: accents, leetspeak, legal forms, street, state and unit words, and number suffixes. Tokens are hashed into 2^25 buckets and weighted by IDF × channel weight.

| Channel | Example | Purpose |
|---|---|---|
| name word, concatenated name, sorted name, name-word pair | `n:bright`, `c:brightclinic`, `p:bright\|clinic` | word order, spacing |
| address word, house number + next word, address bigram | `a:foxworth`, `b:890_foxworth`, `d:union_hills` | street identity |
| character 4-grams of the name and of long address words | `g:rint`, `h:olum` | typos, run-together words |
| **house number × name word** | `k:115\|classic` | generic names with truncated addresses |
| **house number × address word** | `m:401\|ahmadabad` | rebranded names at a known address |
| **phonetic skeleton** of name words | `f:lksm` (Lakshmi = Laxmi) | romanization variants |

**Retrieval**
- Each S2/S3 record queries a sparse index of S1. The score is a sparse matrix product normalized by S1 length, run on 8 workers sharing a memory-mapped index.
- Tokens that are very frequent in S1 are dropped from the index: more than 2,000 occurrences, or 300 for character grams.
- A country mismatch halves the score. Country is treated as an opaque label.

**Adaptive depth**
- Each record keeps its best 8 S1s, plus any S1 scoring at least 0.55 × its best score, up to 100.
- Records with many near-ties, such as common names, therefore get deep lists, and clear-cut records get short ones.

**Candidate pairs generated**
- **Test:** 118,060,520 (S2/S3 record, S1) pairs, about 11.8 per S2/S3 record. Every test S1 has at least one candidate.
- **Train:** 114,711,858 pairs.

**How we ensured true matches were not lost.** Every blocking change was measured on labelled train queries with the production rule (`src/evaluate_blocking.py`):

| Setting | Pair recall | Recall, records with an address | Pairs/record |
|---|---|---|---|
| Previous channels | 98.48% | 98.94% | 10.0 |
| + k, m, f channels | 98.74% | 99.28% | 7.7 |
| + depth rule (final) | **98.86%** | **99.37%** | 10.4 |

- The blocking ceiling, meaning a perfect matcher restricted to our candidates, is **0.9967** macro F0.5 on train.
- Most remaining misses are address-less records whose generic name is shared by more than 20 S1 entities. A matcher could not resolve those even if they were retrieved.
- `candidate_pairs.tsv` contains **exactly** the pairs the models scored.

---

## 4. Matching Model

**Features used.** There are about 94 stage-1 features per pair (`src/features.py`).

- **Name features:**
  - rapidfuzz ratio, token-set, token-sort and partial ratios, and Jaro-Winkler, computed on the normalized name and on the core name (legal forms removed)
  - exact-name and exact-core-name flags
  - legal-form signature agreement
  - name lengths
  - number of S1 entities sharing the core name
  - domain-name similarity
- **Address features:**
  - the same similarity measures on the canonical address
  - house-number equality, Levenshtein distance, length difference, containment, last-digit and log-numeric difference, and suffix agreement
  - similarity of all numbers
- **Other:**
  - IDF-weighted token overlap per blocking channel (shared mass, relative to each side's total)
  - IDF of the rarest unmatched name and address word on each side
  - blocking rank, score and margin to the best candidate
  - how often the S1 appears as a candidate
  - country agreement

**Cross-encoders (stage 3).**
- **Input:** both raw records read together, `name | address (S2/S3)` [SEP] `name | address (S1)`, with at most 96 tokens.
- **CE1: `paraphrase-multilingual-MiniLM-L12-v2`**
  - Trained on 400k hard pairs per model.
  - fp32 on a GTX 1650, with the embedding table frozen.
  - Scores pairs with stage-1 probability between 0.02 and 0.98.
- **CE2: `xlm-roberta-base`**
  - Trained on 299k pairs per model.
  - fp16 on an RTX 3050 laptop.
  - Scores the 4.9M most uncertain of 7.6M pairs in the 0.005–0.995 band.
- **Out-of-fold scores:** each model is trained on one S1-fold group (folds 0–2 or folds 3–4). Train pairs are scored by the model that did not see them, and each test pair by one of the two models.
- **Effect on stage 2:** on the 1.88M hard train pairs, adding CE1 alone cut stage-2 log loss by 12%.

**Stage-2 features** (`src/stage2.py`, `src/context.py`), computed on live pairs (stage-1 probability ≥ 0.003):
- **Competition:**
  - rank of the pair and gap to the best alternative, both among the record's candidates and among the S1's claimants
  - number of strong claimants per S1, in total and per source
  - total probability mass per S1
- **Consensus:**
  - whether the record's house number and name agree with the S1's other strong claimants
  - similarity to the strongest other claimant
- **Context from other confident copies:**
  - *Deviation support:* record words that are missing from the S1 but present in its other confident copies (aliases).
  - *Copy-of-copy decoys:* the other copy with the most similar address, exact-address equality, and name similarity to it.
  - *Siblings:* records with the same name and house number, and whether they are linked to this S1 or another.
  - *House-number edit pattern:* single-digit deletion, number of digits changed, common prefix and suffix, numeric difference.
  - *Empty-address context:* how many live candidates with the identical name an address-less record has.
- **Cross-encoder features** for each of the two models: the score, its logit, its gap to the record's other candidates, and the best other score for the S1.
- A subset of the stage-1 features.

**Model type:**
- **Stage 1:** XGBoost with hist trees, depth 8, learning rate 0.1, early stopping (719 rounds), 5 fold models, trained on the GPU.
- **Stage 2:** XGBoost, depth 8, learning rate 0.05, 2,000 rounds (tuned on fold 0), 5 fold models.
- **Cross-encoders:** as above.

All models are MIT or Apache-2.0 licensed, and far below 8B parameters.

**Threshold selection method.** There is no single threshold. The decision is taken per S1 entity:

1. Each S2/S3 record is linked to at most one S1, its best one.
2. For each S1, with claims sorted by probability, the number of links k maximizes the **expected** F0.5, E[1.25·TP_k / (0.25·|Y| + k)].
3. An empty prediction is chosen when P(no true match) is higher.
4. The expectation is estimated by Monte-Carlo sampling of the truth (200 draws). Each sample respects that a record belongs to at most one S1.

On train this beats the best global threshold (0.98988 vs 0.9898).

On test, a **Saerens-style EM label-shift correction** is applied per country first.
- It re-estimates the probability that a record has a match, because test has far more decoys than train.
- The estimated priors are 0.840 for US, 0.827 for India and 0.775 for France, against 0.923 on train. Probabilities are rescaled accordingly.
- The estimator was validated on train with artificial shifts, and recovered the true prior within 0.0002.

---

## 5. Results & Error Analysis

**F_0.5 score (macro).** Out-of-fold over all 2,206,821 train S1 entities: **0.9899** (v8, final).

| Version | Main change | OOF F0.5 | Public LB |
|---|---|---|---|
| v5 | previous two-stage pipeline | 0.9731 | 0.962 |
| v6 | + transliteration of Indic scripts, adaptive blocking depth | 0.9850 | 0.976 |
| v7a | + k/m/f blocking channels, context features, MC decision | 0.9872 | – |
| v7 | + MiniLM cross-encoder | 0.9892 | 0.982 |
| v7b | + tuned stage 2 (depth 8, 2,000 rounds), EM label shift | 0.9894 | – |
| **v8** | **+ xlm-roberta cross-encoder** | **0.9899** | **0.985** (rank 494 / 5,790) |

**Common false positives (wrong merges).** Wrong links cost about 0.18 points, about 17% of the remaining train loss.
- **Near-copy decoys:** the same address with one name word replaced ("Erwan Saad Groupe" vs "Erwan Saad Club").
- **House number shifted by a few** (111 → 120).
- **A record linked to a singleton S1** that has a similar name.

**Common false negatives (missed matches).**
- **Address-less records whose name is shared by several S1 entities.** For example, "Blue Alliance LLC" with no address matches about 40 identical S1s. These cost about 0.6 points on train.
  - Nothing in the record identifies the right entity. We checked names, IDs and row order, and none carry a signal.
  - The expected-F rule therefore correctly leaves them unlinked.
- **Blocking misses (0.34 points):** truncated addresses combined with a changed name, and rebrands ("Xylofaye | BLOCK 01, AHMEDABAD").
- **Uncertain copy-vs-decoy decisions** on records that do have an address.

Loss by segment (v7, train OOF):
- S1 entities without an address-less copy score 0.9948.
- S1 entities with one score 0.955.
- For France, the model-simulated test score rose from 0.973 (v7) to 0.980 (v8) with the xlm-roberta cross-encoder.

---

## 6. Conclusion

- A carefully engineered blocking step plus gradient-boosted pair models took us from 0.948 to 0.976 on the leaderboard.
- The largest later gains came from three things that pair features cannot see:
  - evidence from an entity's other records (collective stage 2)
  - joint reading of both raw records by multilingual transformers
  - decisions that optimize the *expected* per-entity F0.5 under the test distribution
- The main lessons:
  - Measure every change with the exact metric, out-of-fold, before training.
  - Separate the blocking ceiling from matcher loss.
  - Accept that some ambiguity (address-less, shared-name records) cannot be resolved rather than guessing.

---

## Appendix

### A. Code Artefacts

`code/business_entity_resolution/`:

```
src/
  config.py          paths, workers (ER_WORK / ER_JOBS environment overrides)
  translit.py        Indic-script -> Latin word dictionary learned from train pairs
  text_norm.py       normalisation + 12-channel blocking tokens
  prepare.py         parallel normalisation / token hashing -> work/<split>/<src>/part_*.parquet
  gt.py              aligns train ground truth with prepared rows
  blocking.py        reverse sparse IDF blocking, adaptive depth
  features.py        stage-1 pair features
  pipeline.py        parallel block / feature / score orchestration
  cross_encoder.py   CE1 (MiniLM): training, OOF / test scoring
  ce2_export.py      CE2 (xlm-roberta) kit export
  ce2_kit.py         CE2 training + scoring on any CUDA GPU (self-contained)
  ce2_import.py      CE2 scores -> pipeline
  context.py         cross-record stage-2 features
  stage2.py          collective stage 2, expected-F decisions, EM label shift
  train.py           5-fold stage 1, CE1, stage 2 -> OOF F0.5
  predict.py         test inference -> output TSVs + official validator
  evaluation.py      exact competition metric
  analyze_errors.py  blocking ceiling + loss by cause / segment
  evaluate_blocking.py  recall vs candidate volume
  run_pipeline.py    runs every step end to end
README.md, requirements.txt
```

**Entry point:** `python src/run_pipeline.py v8`. It runs every step, including the GPU kit, and ends with `output/matching_results_v8.tsv` and `output/candidate_pairs_v8.tsv` plus the validator result. The README gives each command separately.

**Hardware used:**
- 8-core CPU, 12 GB RAM, GTX 1650 (4 GB).
- An RTX 3050 laptop GPU (4 GB) for the xlm-roberta kit.

**Run time:**
- About 12 h for the full pipeline.
- About 3 h on the second GPU for CE2.

### B. Additional Results

**Blocking ceiling B vs actual (train OOF):**

| | v6 | v7 |
|---|---|---|
| Blocking ceiling B | 0.9952 | 0.9967 |
| Actual F0.5 | 0.9850 | 0.9892 |

**Cross-encoder value** on 1.88M hard train pairs:

| | Stage-2 log loss | AUC |
|---|---|---|
| Stage 2 alone | 0.207 | 0.955 |
| Stage 2 + CE1 | 0.183 | 0.965 |

**Stage-2 capacity** (fold 0):

| Setting | F0.5 |
|---|---|
| 600 rounds, depth 7 | 0.98909 |
| 2,500 rounds, depth 8 | 0.98925 |

**Decision rule** (v7 OOF):

| Rule | F0.5 |
|---|---|
| Best global threshold | 0.9891 |
| Plug-in expected F | 0.98910 |
| Monte-Carlo expected F | 0.98920 |

**Compliance:**
- No external data, APIs, geocoding or lookups are used.
- Dictionaries are learned from the provided train pairs or are generic abbreviation lists.
- No training on test labels.
- The label-shift EM uses only the model's own test probabilities.
