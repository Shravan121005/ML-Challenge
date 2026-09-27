# Revised Implementation Plan to Target F₀.₅ ≥ 0.993

**I would keep your existing stage-1/stage-2 pipeline, but expand it into a system that combines better candidate retrieval, evidence from other copies, a multilingual pair model, and entity-level decision-making.**

The biggest change is this: **do not make the cross-encoder responsible for the entire improvement.** Your analysis reports that most training loss comes from missed matches, including candidates never retrieved and matches dropped despite supporting evidence. Those require changes beyond a stronger pair classifier. [^plan-15-25]

The plan below targets **0.993**, but its numerical checkpoints are **engineering objectives—not predicted gains or a score guarantee**. The actual improvement must be established through experiments on your data.

## 1. Define the score requirement before changing models

Your reported baseline is **0.976 on the leaderboard and 0.985 out-of-fold**. Reaching 0.993 requires a leaderboard improvement of **0.017**, equivalent to removing approximately **70.8% of the current score deficit**. [^plan-3]

Instead of assigning speculative gains to each feature, manage two measurable sources of loss:

| Loss component | Proposed target |
|---|---:|
| Loss caused by true matches missing from the candidate set | **≤ 0.0015** |
| Additional loss caused by classification and final decisions | **≤ 0.0055** |
| **Total loss allowance** | **≤ 0.0070** |
| **Resulting score** | **≥ 0.9930** |

These components can be measured without double-counting.

Let **B** be the score obtained by a perfect matcher that can select only from your generated candidates. Then:

$$
1-F_{\text{actual}}=(1-B)+(B-F_{\text{actual}})
$$

Therefore, the working objective becomes:

$$
\boxed{B\geq0.9985 \quad\text{and}\quad B-F_{\text{actual}}\leq0.0055}
$$

**This is the central requirement for the new plan.** Measure it on labelled validation data; it is not directly measurable on the unlabelled test set.

---

## Phase A — Build a reliable evaluation and recoverability framework

### A1. Freeze and reproduce v6

Keep `models/v6/`, its predictions, and its candidate files unchanged, as your current plan already requires. Every experiment should receive a separate version tag. [^plan-197-201]

Create a per-Source-1 evaluation report containing:

**True match count, retrieved true match count, predicted match count, true positives, false positives, false negatives, entity score, country, missing-address involvement, and name-collision count.**

Use the exact competition metric—not a global pair-level F-score. The competition averages F₀.₅ across Source 1 entities and gives a true singleton either 1 for an empty prediction or 0 for any predicted match. [^problem-173-184]

For non-singleton cases, the supplied formula is equivalent to:

$$
F_{0.5}=\frac{5TP}{5TP+4FP+FN}
$$

### A2. Calculate the blocking ceiling

For each validation entity, return all and only its true matches that survived candidate generation.

When an entity has $m$ true matches and $k$ survived retrieval:

$$
F_{0.5}^{\text{oracle}}=\frac{5k}{4k+m}
$$

Assign true singletons a score of 1, then average over entities.

Calculate this ceiling **after every candidate-filtering stage**, not just the initial retrieval. This identifies whether the blocker, a pruning rule, or the matcher is responsible for the remaining gap.

### A3. Replace pair-random validation with entity-grouped validation

As a starting configuration, reserve approximately **10% of entity groups as a locked final holdout**, and use three-fold development validation on the remaining groups.

Keep every Source 1 entity and its labelled copies together. Group repeated decoy records appropriately, and ensure held-out records cannot enter training through **negative candidate pairs**, alias features, or sibling features.

Build learned normalization, retrieval training, profiles, and stacking features inside the appropriate folds. Group-based cross-validation is designed to keep groups non-overlapping; the grouping itself must reflect your entity-resolution problem. ([scikit-learn.org](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html))

### A4. Add distribution-shift tests

Your current validation excludes France, and the plan estimates a higher decoy rate in test. Both are reasons to add stress tests. [^plan-54-66]

Run:

- **Country-held-out tests:** US → India and India → US.
- **Decoy-mixture tests:** vary available labelled decoy distractors while preserving the evaluated entities’ true matches.
- **Difficult-segment tests:** empty addresses, generic names, truncated addresses, singleton entities, and competing candidates.

The country-held-out tests assess transfer behaviour; **they do not establish a French score**.

**Phase A deliverable:** a reproducible baseline, exact blocking ceiling, and an error report identifying which changes could recover the most *entity-level score*.

---

## Phase B — Build higher-recall blocking without expanding everything

Your analysis attributes approximately **0.0049 of training score loss to blocking**, including missing token overlap and candidates discarded by the depth rule. Merely increasing every candidate list was found to be expensive. [^plan-68-78]

The replacement should be a **union of complementary retrieval channels, with extra retrieval reserved for difficult records**.

### B1. Introduce complementary candidate channels

| Retrieval channel | Proposed implementation | Main problem addressed |
|---|---|---|
| Existing token retrieval | Retain the current channel as the baseline | Straightforward matches |
| Character-level retrieval | Search name and address character n-grams separately | Spelling errors, truncation, spacing differences |
| Component conjunctions | Combine house number with name/locality tokens; use available postal fragments | Short addresses containing otherwise-common tokens |
| Alternate phonetic forms | Add alternate retrieval representations without replacing original text | Transliteration and romanization variants |
| Learned multilingual retrieval | Retrieve nearest neighbours from entity-trained embeddings | Cases missed by lexical overlap |
| Profile-based rescue | Search aliases and address variants from reliable copies, introduced in Phase C | Rebrands and incomplete reference text |

Supervised contrastive blocking provides a research-backed basis for the learned retrieval channel: SC-Block trains record representations and uses nearest-neighbour search to construct candidate sets. Its reported results support testing the approach, not assuming equivalent performance on your dataset. ([arxiv.org](https://arxiv.org/abs/2303.03132))

A concrete multilingual embedding starting point is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Its model card identifies it as a sentence-embedding model under Apache-2.0. Start with a frozen-model benchmark, then test fine-tuning on your labelled training entities. ([huggingface.co](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2))

### B2. Make retrieval depth adaptive

Use a larger candidate budget when the record has a generic name, a truncated or missing address, disagreement between retrieval channels, or a small gap between its leading candidates.

As an **initial experiment grid**, compare candidate budgets such as 5–10 for easy records, 20–30 for moderate cases, and 50–100 for difficult cases. These are proposed settings to test—not fixed production limits.

Crucially, do not discard a candidate found only by the new retrieval channel merely because it fails the old lexical-score ratio rule.

### B3. Measure recall against cost

For each change, report the blocking-oracle score, pair recall, total unique candidates, candidates per Source 1 entity, high-percentile candidate counts, runtime, and memory.

Start by exploring configurations within approximately **1.5× the measured baseline candidate volume**, but compare the actual score-versus-size trade-off rather than enforcing an arbitrary cap.

Candidate-set size matters to final evaluation, not only runtime. The challenge explicitly considers smaller candidate sets alongside matching quality. [^problem-3-6]

**Phase B exit target:** blocking-oracle macro-F₀.₅ **≥ 0.9985**, with a documented candidate-size trade-off. When it remains below that target, focus on the remaining retrieval failures before scaling neural matching.

---

## Phase C — Add reliable cross-record evidence and sparse-record recovery

This is the most important expansion beyond independent pair scoring.

Your plan already identifies cases where a rebrand alias appears in another copy, and cases where a decoy shares address errors with a genuine copy. [^plan-80-88]

### C1. Build provisional entity profiles from high-precision matches

After an initial scoring pass, select a conservative set of provisional matches to act as **supporting records**.

Choose the selection rule through observed held-out precision and complementary evidence—not simply because a model outputs `0.999`.

For each Source 1 entity, construct a profile containing:

**Observed aliases, rare name tokens, address variants, parsed house-number variants, locality tokens, source-specific copy counts, and contradictory evidence.**

Every profile feature must retain its origin. For example, an address from another record is **supporting evidence**, not an address that was actually present in the query.

### C2. Run one controlled rescue pass

Revisit unresolved queries against these profiles.

For example, a query may match a rare alias found in a reliable copy even though that alias is missing from Source 1. A partial address may agree with a fuller address in another source. These are proposed recovery mechanisms grounded in the patterns your analysis describes. [^plan-118-125]

Use a controlled process:

**Initial scoring → provisional profiles → rescue retrieval and scoring → final decisions.**

Do not recursively promote weak matches until they appear to confirm one another. Freeze the initial supporting-record set during the rescue pass, and keep provisional matches reversible when contradictory evidence appears.

When evaluating a query, exclude that query from the evidence used to support itself.

### C3. Learn copy-versus-decoy patterns

Extend the house-number features into a **learned edit-pattern model**.

Using labelled training pairs, measure digit insertions and deletions, substitutions, token replacements, punctuation changes, reordering, and address truncation. Compare these patterns against genuine hard negatives.

Feed the resulting evidence into stage 2. Do not hard-code that a deleted digit is always a real match or that a shifted house number is always a decoy; those patterns in your file are examples, not universal rules. [^plan-85-87]

### C4. Separate recoverable empty-address cases from genuinely ambiguous ones

Use three categories:

| Empty-address case | Proposed treatment |
|---|---|
| Name is distinctive among plausible references | Score normally, including decoy risk |
| Several references share the name, but reliable peer evidence distinguishes one | Evaluate through the profile-aware matcher |
| Several references remain indistinguishable with all available evidence | Retain uncertainty; do not force a match |

Copy counts should remain **soft evidence**, never mandatory quotas. The problem explicitly allows zero, one, or many copies per Source 1 entity. [^problem-10-12]

Your plan estimates approximately **0.005 of test loss** from ambiguous empty-address records. That estimate must be investigated rather than assumed to be a proven lower bound. [^plan-41-52]

The implication is important: **if 0.005 really remains unavoidable, every other error combined must fit within 0.002 to reach 0.993.** That is arithmetic, not a forecast.

**Phase C exit target:** a measured reduction in sparse-record and rebrand loss, without a compensating increase in false merges.

---

## Phase D — Train complementary matchers and strengthen unseen-country handling

### D1. Keep the structured matcher

Retain your existing stage-1/stage-2 model and add the validated features from Phases B and C.

The structured model should receive retrieval provenance, candidate rank and margins, raw and normalized similarities, numeric-edit features, profile support, contradictory evidence, and source-level context.

This preserves the strengths of your current system rather than replacing it wholesale.

### D2. Add a genuine multilingual cross-encoder

Use a pair-classification model that jointly reads both records, rather than treating embedding similarity as a match probability.

A concrete starting backbone is **`distilbert/distilbert-base-multilingual-cased`**, with a task-specific classification head. Its model card lists **134 million parameters and Apache-2.0**, within the challenge’s stated model size and licence category. ([huggingface.co](https://huggingface.co/distilbert/distilbert-base-multilingual-cased)) [^problem-169]

Serialize the fields explicitly—for example, business name, business address, and available parsed components—while preserving the original text.

Transformer sequence-pair classification is an established entity-matching approach, as demonstrated by Ditto. That supports the experiment; it does not establish the score it will achieve here. ([arxiv.org](https://arxiv.org/abs/2004.00584))

### D3. Train on the errors that matter

Build the training mixture from genuine labelled positives and difficult labelled negatives:

**Same-name wrong entities, same-address different businesses, nearby candidate alternatives, decoys resembling real copies, rebrands, missing fields, and singleton-related false positives.**

Retain representative easy examples as well. Otherwise, the model and its probability calibration would be trained on an artificially difficult distribution.

For augmentation, derive formatting and corruption patterns from the provided training records. Do not automatically assign a negative label just because a name or house number was changed.

### D4. Route more than the existing uncertainty band

Your original plan limits the cross-encoder to pairs with stage-2 probabilities between 0.02 and 0.98. [^plan-164-170]

Expand the routing experiment to include:

**Model disagreement, close competing candidates, profile contradictions, singleton-risk cases, and patterns associated with confidently wrong out-of-fold predictions.**

The selection rule must use observable features at inference—not knowledge of which test predictions are wrong.

Audit a sample outside the routed set to measure what the router misses. Cross-encoders evaluate pairs individually and are commonly used after retrieval because of that additional computation. ([sbert.net](https://sbert.net/docs/cross_encoder/usage/usage.html))

### D5. Handle France without destroying identity information

Keep raw text alongside normalized representations. Test punctuation and accent handling, number-prefix parsing, numeric suffix preservation, and alternate abbreviation forms supported by the supplied records.

Do not permanently delete potentially distinguishing name words such as “Groupe.” Your own French examples include names differing by only one word. [^plan-54-60]

Use language-transfer tests to choose robust features and regularization. Do not fit a France-specific calibrator from model-generated pseudo-labels and then report its confidence as validation.

There is also a useful numerical requirement. **At the reported 15% France share**, if US and India together score 0.995, France would need approximately:

$$
\frac{0.993-0.85(0.995)}{0.15}=\mathbf{0.9817}
$$

This is a whole-test planning illustration based on your reported mix; public and private subset proportions may differ. It shows why unseen-country performance cannot be treated as a minor finishing adjustment. [^plan-54-55]

**Phase D exit target:** the combined matcher improves actual held-out macro-F₀.₅ after final decisions, including transfer tests—not merely pair accuracy or model confidence.

---

## Phase E — Improve calibration and final entity-level decisions

Your pipeline already uses `expected_f_assignment`. **Audit and extend it rather than assuming a generic threshold will be better.** [^plan-101-107]

### E1. Distinguish three different situations

The decision layer should distinguish:

**A query with no matching Source 1 entity; a query whose true match may have been missed by retrieval; and a query with one or more plausible retrieved candidates.**

These should not all become the same “low confidence” outcome. The second case should trigger targeted retrieval where useful, rather than immediate rejection.

Separately, estimate the probability that a Source 1 entity is a **true singleton**, using its complete candidate evidence. No retrieved candidates and no true matches are not equivalent.

### E2. Calibrate the combined model on held-out predictions

Compare simple global calibration against source- or missingness-specific calibration where there is adequate labelled support.

Fit calibration after the final retrieval and model-routing configuration is established, using predictions independent of the underlying model’s training. This separation is necessary to avoid optimistic calibration. ([scikit-learn.org](https://scikit-learn.org/stable/modules/calibration.html))

Do not assume a single global odds multiplier corrects unseen-language behaviour.

### E3. Optimize the predicted set, including the empty set

For a predicted match set $S$ and unknown true set $Y$, the competition formula implies:

$$
U(S)=\mathbb{E}\left[\frac{5|S\cap Y|}{4|S|+|Y|}\right]
$$

For the empty prediction:

$$
U(\varnothing)=P(Y=\varnothing)
$$

Use this as the decision objective, with an explicitly documented approximation to the unknown joint distribution.

Do not silently replace **expected F-score** with **F-score computed from expected counts**. Research on F-measure maximization shows that inference assumptions and label dependencies matter; sibling records should not automatically be treated as independent evidence. ([jmlr.org](https://www.jmlr.org/papers/v15/waegeman14a.html))

### E4. Resolve small groups of competing assignments

For difficult local groups, compare combinations of keeping, dropping, or reassigning contested links, including leaving records unmatched.

Allow many S2/S3 records to match one S1. Verify the deduplicated-reference ownership property against training before enforcing at most one S1 assignment per query.

Start with bounded local search or beam search on small contested groups, and retain the existing decision rule as a fallback for large groups. This is a proposed approximation, not a claim of globally optimal decoding.

**Phase E exit target:** the combined system satisfies the score-loss budget on held-out data, with particular attention to singleton false merges.

---

## Phase F — Confirm the result and preserve scalability

### F1. Evaluate the complete pipeline

Use the locked holdout only after selecting the design through development folds.

Report actual macro-F₀.₅, the blocking ceiling, the remaining matcher gap, country results, singleton errors, empty-address loss, candidate volume, runtime, and memory. Use a paired, entity-grouped uncertainty analysis when comparing versions.

**A validation result above 0.993 is evidence of progress—not proof of a 0.993 test score.** France still lacks provided labels.

### F2. Benchmark the neural workload before scaling it

Your plan specifies a **4 GB GTX 1650**. Treat memory fit and throughput as measurements to establish, not assumptions. [^plan-167-179]

A starting pilot should test short field-aware inputs, micro-batches of one or two, gradient accumulation, and mixed precision where stable. Cache embeddings and intermediate predictions, and benchmark both training and inference on representative record lengths.

Do not schedule the full run around the original unverified “two million pairs in 45 minutes” estimate.

### F3. Export the real candidate set

Define exactly where retrieval ends and matching begins. Export every pair fed across that boundary, including second-pass rescue candidates—not only accepted matches.

The challenge requires `candidate_pairs.tsv` to reflect the actual candidate set supplied to the matcher, with final matches forming a subset. [^problem-104-125]

Validate both TSV files, all Source 1 rows, IDs, duplicates, and candidate membership before submission.

### F4. Keep the training and inference process within the supplied rules

Use the provided records for task-specific training and evidence. Do not add external business data, geocoding, or internet-derived geography mappings. Do not self-train on test records unless the organizer explicitly permits it; distinguish reproducible cross-record inference from training on test-derived labels. [^problem-214-230]

Limit leaderboard submissions to materially different, preselected candidates. The public leaderboard covers only part of the test set; the private leaderboard determines the final leaderboard outcome. [^problem-195-201]

---

## Recommended execution sequence

| Version | Implementation focus | Required evidence before promotion |
|---|---|---|
| **v6-audit** | Exact evaluation, safe folds, blocking ceiling | Reproduced baseline and trustworthy error attribution |
| **v7-retrieval** | Complementary channels and adaptive depth | Higher blocking ceiling with an acceptable candidate-size trade-off |
| **v8-context** | Provisional entity profiles, aliases, sparse-record rescue | Actual recovered score without excess false merges |
| **v9-matcher** | Hard-negative training and multilingual cross-encoder | Incremental end-to-end gain over the structured matcher |
| **v10-decision** | Calibration, singleton handling, local assignment | Reduced decision loss under the exact macro metric |
| **v11-final** | Combined pipeline, locked evaluation, submission audit | Validated score, reproducible outputs, measured resource use |

**The route to 0.993 is to recover information the current pipeline misses, then make better decisions with that information.** Start with the evaluation and retrieval work, follow with cross-record evidence, and only then scale the neural matcher. The decisive checkpoints are a candidate ceiling around **0.9985 or better** and an additional matching-and-decision loss of **0.0055 or less**—not a sequence of assumed gains from increasingly complex models.

---

## References to supplied files

The following references identify the source documents and line ranges cited in the original plan. External research and documentation links are retained inline above.

[^plan-15-25]: `future implementation.md`, lines 15–25 — Reported training-loss decomposition.
[^plan-3]: `future implementation.md`, line 3 — Reported v6 leaderboard and out-of-fold scores.
[^plan-197-201]: `future implementation.md`, lines 197–201 — Versioning, validation, and preservation of v6.
[^problem-173-184]: `Pasted markdown(7).md`, lines 173–184 — F₀.₅ formula, macro-averaging, and singleton scoring.
[^plan-54-66]: `future implementation.md`, lines 54–66 — France distribution and estimated test decoy rate.
[^plan-68-78]: `future implementation.md`, lines 68–78 — Blocking misses, causes, and candidate-depth trade-offs.
[^problem-3-6]: `Pasted markdown(7).md`, lines 3–6 — Scalability and candidate-set size in final ranking.
[^plan-80-88]: `future implementation.md`, lines 80–88 — Rebrands, decoys, and house-number patterns.
[^plan-118-125]: `future implementation.md`, lines 118–125 — Other-copy, alias, sibling, and copy-count features.
[^plan-85-87]: `future implementation.md`, lines 85–87 — Example house-number changes.
[^problem-10-12]: `Pasted markdown(7).md`, lines 10–12 — Reference-source and zero/one/many matching definitions.
[^plan-41-52]: `future implementation.md`, lines 41–52 — Empty-address ambiguity and estimated loss.
[^problem-169]: `Pasted markdown(7).md`, line 169 — Model licence and parameter-count constraint.
[^plan-164-170]: `future implementation.md`, lines 164–170 — Proposed cross-encoder and uncertainty-band routing.
[^plan-54-60]: `future implementation.md`, lines 54–60 — French record formats and ambiguous-name examples.
[^plan-54-55]: `future implementation.md`, lines 54–55 — Reported France share of test entities.
[^plan-101-107]: `future implementation.md`, lines 101–107 — Calibration probe and `expected_f_assignment`.
[^plan-167-179]: `future implementation.md`, lines 167–179 — Proposed hardware and unverified neural-workload estimates.
[^problem-104-125]: `Pasted markdown(7).md`, lines 104–125 — Candidate-file definition, format, and match-subset requirement.
[^problem-214-230]: `Pasted markdown(7).md`, lines 214–230 — External-data restrictions and fair-play rules.
[^problem-195-201]: `Pasted markdown(7).md`, lines 195–201 — Public/private leaderboard and full-test submission requirements.
