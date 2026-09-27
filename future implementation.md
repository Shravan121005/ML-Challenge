# Future implementation plan (after v6)

Written 2026-09-27, after v6 scored **0.976** on the leaderboard (out-of-fold on train: 0.9850). The leader is at 0.9889, so the gap is **1.3 points**.

Every number below comes from measurements on the saved v6 outputs. The scripts are in `work/analysis_v6/`:
- `oof_analysis.py`: loss decomposition on train, by cause and by segment.
- `compare_train_test.py` and `test_uncertain.py`: train vs test difficulty, calibration, and the model-simulated test score.
- `empty_addr.py`, `train_uncertain.py`, `blockmiss.py`, `blockmiss_examples.py`, `siblings.py`, `country_profile.py`: deep dives, with raw examples.
- `odds_probe.py`: how sensitive the decision rule is to linking more or less aggressively.

## 1. Where v6 loses points

### 1.1 Train, out-of-fold (loss 1.50 points)

| Cause | Points lost | Share |
|---|---|---|
| **Blocking miss**: the true S1 never became a candidate (116,773 records, recall 98.5%) | 0.49 | 33% |
| **Dropped**: the true S1 was the record's top choice, but the probability was too low to link | 0.36 | 24% |
| **Dropped**: the record's top choice was another S1 and nothing was linked | 0.33 | 22% |
| Wrong link to an unmatched (decoy) record | 0.12 | 8% |
| Singleton S1 given a link | 0.10 | 7% |
| Wrong link to a record that belongs to another S1 | 0.07 | 5% |
| Stolen or pruned | 0.03 | 2% |

About 78% of the train loss is **missed matches**, and only about 20% is wrong links.

### 1.2 Test (leaderboard 0.976, loss 2.4 points)

The stage-2 probabilities are well calibrated on train. Simulating the score from them gives 0.9891 against an actual 0.9899 (both measured on the pairs blocking found). Applied to test, the same simulation gives:

| S1 country | Train | Test |
|---|---|---|
| US | 0.9893 | 0.9862 |
| India | 0.9889 | 0.9826 |
| **France** | not present | **0.9734** |

Subtracting blocking losses gives a predicted score of about 0.978, against the actual 0.976. So the test set's **extra difficulty is mostly something the model can already see**: it is simply less sure on test. About 0.2 points is miscalibration on top, most likely from France.

## 2. Shortcomings

### S1. Records with an empty address, mostly unfixable
- These records are 3.3% of S2/S3, yet they cause:
  - 40% of all uncertain decisions
  - 91% of "dropped, top choice was another S1"
  - 46% of "dropped, top choice was the true S1"
  - 33% of blocking misses
  - 28% of wrong links
- 97.7% of them *are* true matches. The problem is **which** S1 they belong to.
- Typical case: "Blue Alliance LLC" with no address has about 40 S1s with the identical name.
- The expected-F rule correctly drops these rather than guessing.
- About 0.6 points of train loss, and roughly 0.5 on test, comes from empty-address records whose name is shared by two or more S1s. **Nothing in the text can resolve these**, so we should accept this loss.
- Only small gains are possible, from priors on how many copies each S1 already has.

### S2. France is not in the training data
- France is 259k S1 entities, 15% of test. Train contains only US and India.
- France has the lowest simulated score (0.973), and twice the share of uncertain records: 10.5%, against 5.0% for US and 6.5% for India.
- If US and India on test behave the way they do on train, France's real score is about **0.95–0.96**. That means France could cost roughly **0.15–0.4 points**.
- French names are much more generic: the 200 most common words make up 67% of all name words, against 39% for US.
- French formats seen in uncertain pairs: "R." for Rue, "RTE." for Route, "IMP" for Impasse, "N°15" / "Nº 16", "33ter". Queries also give the département (Gironde, Loire-Atlantique) where the S1 gives the région (Nouvelle-Aquitaine, Pays de la Loire).
- Typical uncertain French pair: the same address, with one name word swapped. For example, "Erwan Saad Groupe" against "Erwan Saad Club", or "Natixis SARL Groupe" against "Natixis Jeunes SARL".

### S3. Test has far more decoy records than train
- An estimated 40% of test S2/S3 records have no match, against 26% in train.
- Almost twice as many test records have a plausible-but-uncertain best candidate: 6.5% of queries, against 3.65% in train.
- These extra decoys are **isolated records**, not copies of entities missing from S1. Only 7.3% of likely-unmatched test records have an exact sibling, against 3.4% in train and 50% for matched records.
- The model learned its prior from train's lower decoy rate, so it may link a little too eagerly on test.

### S4. Blocking misses (0.49 points; about 0.33 of them fixable)
Re-scoring 30,000 missed matches shows why they were cut:
- **24% share no indexed token with the true S1.**
  - Typical causes:
    - **Truncated Indian addresses** ("Classic Sofware Private Limited | 115, Bombay, Mumbai, MH"): the city and state tokens are too frequent and are dropped by the MAX_DF_S1 = 2000 cap.
    - **Romanization variants** after transliteration (லக்ஷ்மி → "lakshmi" against S1 "laxmi").
    - **Rebrand names** with a partial address ("Xylofaye | BLOCK 01, AHMEDABAD").
- **76% are scored but cut by the depth rule.**
  - 37% of them rank 100 or lower. 41% of the cut misses have a generic name shared by more than 10 S1s.
  - The rest sit at ranks 5–99, below 0.6× the best score. Typically the house number has a typo *and* a name word changed ("Better Chemical | 32 Pond Spring" against "329 Pond Spring").
- Loosening the rule alone does not pay off. K_MIN = 20, TOP_K = 200 would recover only 27% of misses, and K_MIN = 30 with RATIO = 0.3 would recover 49%. Each would at least double or triple the number of pairs, since today there are about 10 candidates per record (estimated, not measured).

### S5. The pair model can't separate real copies from decoys in the uncertain band
- About 90k train records with an address have a best probability between 0.2 and 0.8, and only 50% of those are real matches.
- Patterns seen in labelled examples:
  - **Rebrands:** "Fayepyra formerly Malappuram Projects…" or "… t/a TM Works Ltd". The alias shows up in *another* copy of the same S1, and the model never looks there.
  - **Decoys made from a noisy copy:** "Patrick Circle, | 58 Mckinley St, Warton" has the same typos ("58", "Warton") as the real copy "Mcbrayer Circle, | 58 Mckinley Street, Warton", but a replaced name word.
  - **House numbers:**
    - Real copies drop or garble a digit: 1518 → 151, 1211 → 121, 2866 → 2867.
    - Decoys shift the number: 111 → 120, 279 → 292, 139 → 150, 2638 → 2640.
- The two dropped-match rows in 1.1, minus their empty-address part, cost about 0.2 points. Wrong links add another 0.2.

### S6. Our validation doesn't look like test
- Out-of-fold 0.985 against leaderboard 0.976. Validation contains no France and has train's lower decoy rate.
- Every threshold and design choice is tuned for train's distribution.
- A useful proxy is available: the **model-simulated test score**, which predicted about 0.978 for an actual 0.976.

## 3. Plan

Items are ordered by value for effort. Gains are honest ranges in leaderboard points (0.001 = 0.1 points).

### Phase A: no retraining (about 30 minutes per probe)

**A1. Calibration probe (addresses S3 and S2).**
- **What:** rerun only the decision step on the saved v6 probabilities, with the probability odds scaled by k = 0.6 (more conservative). Submit it as `v6b`.
- **Evidence:**
  - On train the decision is flat. k = 0.7 scores 0.98495 against 0.98496, and k = 0.5 scores 0.98474.
  - On test, k = 0.5–0.7 changes 34k–64k links: 50% India, 28% US, 20% France.
  - If the leaderboard goes up, test is over-linking. Then tune k, possibly per country, with France separate.
- **How:** add `--odds-scale k` (and optionally `--odds-scale-country france:k`) to `predict.py` before `expected_f_assignment`. Run with `--skip-prepare --skip-block --skip-score --tag v6b`. Validator included.
- **Expected:** −0.02 to +0.2 points. It costs one leaderboard submission.

**A2. Print the model-simulated score (addresses S6).**
- **What:** `predict.py` also prints the simulated test score overall and per country.
- **Why:** every future submission then comes with a test-side prediction. This is the only offline signal we have for France.

### Phase B: better stage-2 features (retrain stage 2 only: `train.py --skip-stage1` about 1 h, then predict with `--skip-score` about 20 min)

These are validated on the train out-of-fold score before anything is submitted.

**B1. Features built from an S1's other copies (addresses S5).** For each (record, S1) pair:
- **Alias evidence:** rare words in the record's name that are missing from the S1 name but appear in the names of the S1's confident copies. This catches "formerly" / "t/a" rebrands.
- **Decoy made from a copy:**
  - Find the other confident claimant of the same S1 whose address is most similar, typos included.
  - Record that address similarity, plus the name similarity and the number of differing name words against that claimant.
  - "Same typos, different name" means a decoy.
- **Sibling agreement:** other records with the same (core name, house number) key. Record how many of them are confidently linked to this S1, and how many to a different one.
- **Copy-count prior:** the S1's confident copies per source compared with the train distribution (per source, 1–3 copies is typical), plus the number of empty-address claimants.

**B2. House-number change features (addresses S5).**
- One number is the other with a digit deleted or inserted (a subsequence).
- Same length, absolute numeric difference.
- Last digit differs by ±1.
- The number of digit positions that changed.
- Add these to stage 1 too in Phase C.

**Expected: +0.05 to +0.15 points.** Keep a feature only if the out-of-fold score improves by at least 0.0003.

### Phase C: full retrain as v7 (about 9–10 h, overnight)

**C1. Blocking recall (addresses S4).** Test each change first with `evaluate_blocking.py`, measuring recall and pairs per query. Adopt it only if recall improves while pairs grow by no more than 1.5×.
- **Phonetic name channel:**
  - Collapse romanization and typo variants: ksh/ks/x, ee → i, oo → u, w → v, ph → f, double letters to single.
  - Optionally add a consonant-skeleton key.
  - Targets the Laxmi/Lakshmi and Sofware/Software cases.
- **House number × name word, and house number × locality tokens:**
  - Rare conjunctions such as `115@classic` or `115@mumbai` rescue truncated addresses with generic names.
  - An earlier name × address conjunction showed no gain. This version is narrower and targets exactly the missed cases, so measure it first.
- **Deeper lists only for generic names:**
  - K_MIN 5 → 20 when the record's name is shared by more than 10 S1s.
  - These are about 40% of the cut misses but a small share of records.
- **Target:** recall 98.5% → about 99.0%. **Expected: +0.1 to +0.2 points.**

**C2. French normalization (addresses S2).**
- A département → région map for the regions seen in test (Gironde → Nouvelle-Aquitaine, Loire-Atlantique → Pays de la Loire, Pas-de-Calais / Nord → Hauts-de-France, and so on).
- French street abbreviations: av/ave → avenue, bd, chem → chemin, pl → place, all → allée, sq, qu → quai.
- Strip "N°" / "Nº" prefixes.
- French stop-words in names: le, la, les, de, du, des, et, l, d, au, aux.
- Filler words to strip: "& Associés", "Et Fils", "Groupe".
- **There are no labels for France, so the check is indirect:** France's uncertain share and simulated score should move toward US levels (10.5% → about 6–7% uncertain). **Expected: +0.05 to +0.2 points.**

**C3. Stage-1 capacity.**
- 10 training parts per source instead of 5, and eta 0.05 instead of 0.1.
- Add the B2 number features.
- **Expected: +0.02 to +0.05 points.** Costs about 1 extra hour.

### Phase D: the big bet, a transformer cross-encoder on uncertain pairs (1–1.5 days)

- **What:**
  - Fine-tune a small multilingual text model (for example multilingual MiniLM-L12, about 118M parameters, fp16 on the 4 GB GTX 1650) on "name | address" vs "name | address" pairs.
  - Use only uncertain pairs (0.02 ≤ p2 ≤ 0.98): about 1.6M in train, about 2M in test.
  - Train it 2-fold by S1: train on folds 0–2 and score folds 3–4, then the reverse.
  - Feed its score into stage 2 as a feature.
- **Why:**
  - The remaining fixable errors are judgements about text patterns: rebrand vs decoy, digit typo vs number shift, French and Indic variants.
  - A learned text model handles these better than hand-written features.
  - Pretraining on many languages should also help France.
  - This is the most likely thing separating 0.976 from 0.989.
- **Prerequisites:** `torch` with CUDA and `transformers` installed, and a one-time model download.
- **Cost:**
  - Training is about 2 × 1.5 h.
  - Scoring is about 45 min per 2M pairs.
  - Then stage 2 is retrained.
- **Expected: +0.2 to +0.6 points, with high uncertainty.** This is the only item with a ceiling near the leader.

## 4. Suggested order and expected outcome

| Step | Time | Result so far (estimate) |
|---|---|---|
| A1 calibration probe (+ A2) | 30 min | 0.976–0.978 |
| B1–B2 stage-2 features → `v7a` | 2–3 h | 0.977–0.979 |
| C1–C3 blocking + France + stage 1 → `v7` (includes B) | overnight | 0.978–0.981 |
| D cross-encoder feature → `v8` | 1–1.5 days | 0.979–0.984 |

Honest outlook:
- **0.98 is reachable with A–C if the France and blocking estimates hold.**
- **Beating 0.9889 needs Phase D to work well**, or a signal we haven't found.
- About 0.5 points of test loss comes from empty-address records with same-name S1s. The text can't resolve these, so the leader must be close to perfect everywhere else.

## 5. Rules carried over

- New outputs get a new tag (`v6b`, `v7a`, `v7`, …) and never overwrite older files.
- Always run `dataset/utils/validate_submission.py`, plus `--check-ids`, before submitting.
- Keep `models/v6/` untouched. Train new models into the `models/` root and copy them to `models/v7/` afterwards.
- Pass flags to worker processes as arguments; shut down workers after each parallel stage; check long jobs hourly.
