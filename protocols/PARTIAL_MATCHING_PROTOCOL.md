# Partial label-matching analysis (O2): protocol

**Status: FROZEN 2026-10-10 (v3).**
- Freeze confirmed by the internal reviewer (2026-10-10 00:27) and the assistant; the author approved O2 on 2026-10-09
  (the project's decision log, not released).
- No intermediate-p value had been computed.
- The text below is unchanged from the reviewed v3, which had SHA-256
  6125767b35bcf30deb6dffdf869f3688e30daa1d0366e2e46fe5ed3d7cf9455c before this status block was replaced. The
  post-stamp hash is in `Paper1/FREEZE_RECORD.md`.

History:
- v1 was revised after the internal reviewer's review of 2026-10-09 14:09: neighbour-controlled batch check, a failure branch, paired
  Monte Carlo errors, no confidence-based onset, and the exact bootstrap recipe.
- v3 added the internal reviewer's three clarifications of 2026-10-10 00:00: fixed neighbours, defined rank/tie comparisons, and
  qualified endpoints. It also narrowed the interpretation-limits wording.

**Kind of analysis.** A secondary, descriptive analysis specified after all primary results were known.
- On the saved-score route the endpoints are already known: p = 0 reproduces A_R and p = 1 reproduces A_L for every
  run. On the direct-inference branch, endpoints are recomputed and shown separately from the primary ones.
- The intermediate values have not been computed.
- Nothing here changes or replaces a primary result.

**Question.** If only part of the test pairs are assembled with the label-matched rule, how much of the AUROC
inflation remains?

## Runs (all 40 fixed-model evaluations; no selection)
| Group | Runs | Source of saved scores |
|---|---|---|
| D4 opinion fusion, nominal mammography-only output | 6 | `results/d4/<task>_s<seed>_K50/predictions.csv` (long format; conditions L, R1..R50) |
| Swin concat / trusted multi-view, both training rules | 24 | `results/crosspair/<model>_<task>_s<seed>_<rule>_K50/predictions_wide.csv` (columns L, R1..R50) |
| Late averaging | 6 | as above |
| MobileNetV3 concat, both rules | 4 | as above |

The manifest is asserted exactly by model, task, seed, rule and K = 50, with no duplicates.

## Definitions
- **Case identity and alignment.** The case key is `mammo_file` (unique per test image), with `case`, `patient_id` and
  `label`.
  - The donor for each case and condition comes from the original pairing maps (D4 `predictions.csv`; crosspair
    `pairing_maps.csv`) or the validated reconstructed maps (`pairing_maps_reconstructed.csv`).
  - Before analysis, case order, `mammo_file`, `patient_id` and `label` must agree across every run of a task and with
    its maps. Any disagreement stops the analysis.
- **p.** The probability that a case's partner is taken from the **label-matched (L) rule**. It is not the fraction of
  label-matching partners.
  - Under the random rule a partner still matches the label with probability π_M·π_U + (1 − π_M)(1 − π_U), where
    π_U = 20/63 and π_M = 123/326 (calcifications) or 146/378 (masses). This is about 0.545 and 0.542.
  - Expected agreement at p is p + (1 − p)[π_M·π_U + (1 − π_M)(1 − π_U)].
- **Grid:** p ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1}.

## Construction from saved scores
- **Assignment draws.** For task t (0 = calcifications, 1 = masses) and replicate r = 1..50:
  `u[r, :] = np.random.default_rng([20261009, t, r]).random(n_t)`, in saved case order.
  - The same u is used for every run of the task (shared masks) and for every p (nested masks).
  - u is archived with the case keys.
- **Mixed score.** s_i(p, r) = L_i if u[r, i] < p, else R_{r,i}. Replicate r pairs mask r with label-independent map
  R_r, so s(0, r) = R_r and s(1, r) = L.
- **Per replicate:**
  - a_r(p) = AUROC(y, s(p, r));
  - d_r(p) = a_r(p) − a_r(0).
- **Estimands:**
  - A(p) = mean_r a_r(p);
  - Δ(p) = mean_r d_r(p) = A(p) − A(0).
  - Implementation test: A(0) = A_R and A(1) = A_L of the primary analysis, to 1e-12 (saved-score route only).
- **Donor-map and assignment Monte Carlo errors.**
  - MCSE_A(p) = SD_r[a_r(p)] / √50;
  - MCSE_Δ(p) = SD_r[d_r(p)] / √50 (ddof = 1).
  - At p = 0, MCSE_A reflects donor-map variability alone; at p = 1 it is zero, while MCSE_Δ generally is not.
  - These quantify the approximation of the finite 50-draw estimand to its randomisation expectation, separately from
    the patient bootstrap.
- **Realised quantities, reported per p:**
  - the realised L-rule assignment fraction (mean and range over r);
  - the realised partner-label agreement (mean and range over r), each next to its expected value.

## Batch check (GPU, minutes; before any intermediate-p value)
Saved scores were produced in batches (size recorded by each evaluation script). Assembling a mixed condition from
saved scores is exact only if a pair's score does not depend on the other pairs in its batch. PyTorch does not
guarantee bit-identical results for batched versus sliced computation, so this is checked empirically.

**Checked runs (prespecified; one retained-weight run per model class and task, 10 in all):**
- concat, aligned, seed 2028;
- trusted multi-view, aligned, seed 2028;
- opinion fusion (D4), seed 2026;
- MobileNetV3, aligned, seed 2026;
- late averaging, seed 2026.

Each is checked on calcifications and masses.

**Probe cases (prespecified).** Per task, 16 benign and 16 malignant cases are drawn without replacement within each
class with `np.random.default_rng([20261009, 99, t])`. The resulting `mammo_file` lists are archived in
`Paper1/generated/o2_probe_cases.json`, with their SHA-256 recorded in the freeze note.

**Procedure for each checked run, probe case i and condition c ∈ {L, R1}:**
- **Neighbour test (the criterion).** The probe pair (i, c) is held fixed at batch position 0, at the run's recorded
  batch size B (8 for all ten checked runs).
  - Positions 1..B − 1 hold the **next B − 1 probe cases, cyclically, in archived probe order** (the order of
    `o2_probe_cases.json` for the task), always in the same slots.
  - It is scored twice: once with those neighbours' L pairs, and once with the same neighbours' R1 pairs.
  - Compare the two probe scores with each other.
  - Compare each with the saved score of (i, c) (a provenance check).
- **Score vectors.** For each run there are three vectors over the 64 probe entries (32 cases × {L, R1}): saved,
  L-neighbour and R1-neighbour.
- **Batch-size-1 diagnostic.** The probe pair is scored alone. This is reported separately and is not part of the
  criterion.
- **Reported for each run:**
  - the maximum and median absolute score change;
  - the number of changed pairwise relations (defined below);
  - the AUROC change on the probe set;
  - evaluation mode, precision (bfloat16 autocast), cuDNN flags, and checkpoint and code hashes.

**Pairwise relations.** For every pair of the 64 probe entries (within and across the L and R1 conditions, because
intermediate-p AUROC mixes them), the relation `<`, `=` or `>` is computed in each of the three vectors. Any relation
that differs between the saved vector and either neighbour vector counts as a changed relation, including a tie that
appears or disappears.

**Screening criterion.** For each checked run, the maximum absolute change in the neighbour test, and against the
saved score, must be ≤ 1e-3, with **zero changed pairwise relations**. The threshold is a prespecified screen, not a
proof of exactness. It will not be relaxed after a failure.
- The probe set holds only 32 cases per task, so a pass is evidence about the tested implementations on those cases,
  not about every checkpoint.

**Branches.**
- **All checked runs pass:** all 40 runs are analysed from saved scores, described as "assembled from saved per-pair
  scores; batch-composition screen passed".
- **A model class fails:**
  - Runs of that class with retained weights are re-scored by direct inference for every p, including p = 0 and
    p = 1. Batches are built in saved case order with the same u.
  - Their direct-inference endpoints are compared with the primary A_R and A_L, and the discrepancies are archived and
    reported.
  - Direct-inference curves are labelled as such and never replace primary results.
  - Runs of that class without weights get no intermediate-p results. They are listed as "intermediate values not
    validated", and their primary endpoints stand.

## Uncertainty (patient-cluster bootstrap; exact recipe of the primary analyses)
- The recipe of `scripts/eval_d4_repairing.py` and `scripts/eval_crosspair.py`:
  - patients = `np.unique(patient_id)` (sorted);
  - for each draw, `rng.choice(patients, len(patients))` with replacement, using `rng = np.random.default_rng(20261007)`;
  - rows are all images of each drawn patient, concatenated in draw order;
  - draws with a single class are skipped and counted;
  - continue until 5,000 draws are accepted.
- The NumPy version and the per-task case order are recorded. A SHA-256 of the accepted draws' patient-index arrays is
  archived, so that identity with the primary resamples can be checked.
- Within each accepted draw, compute mean_r AUROC for every p, and Δ(p) as that draw's A(p) minus its A(0). Fixed
  masks and scores travel with each drawn image.
- **Percentile 95% intervals** for A(p) and Δ(p) are **pointwise**: per run and per p. They are conditional on the
  fitted models, the 63-image donor bank and the realised maps and masks.

## Reporting (descriptive; no decision rules)
- Per run and p:
  - A(p) and Δ(p), each with its pointwise 95% interval;
  - MCSE_A(p) and MCSE_Δ(p);
  - the expected and realised L-rule fraction and label agreement.
- **Optional descriptive marker.** The smallest grid p at which the point estimate Δ(p) exceeds 0.02, explicitly
  grid-dependent, with any later re-crossing shown. It is not a confidence-supported threshold, an onset or a test.
  Minima of pointwise bounds are not reported as having joint coverage.
- **Main figure:**
  - A(p) curves for each run, faceted by output and pipeline (D4 nominal mammography-only output; Swin jointly
    trained fused output; late averaging; CNN fused output);
  - a compact control panel of random-trained runs;
  - endpoints marked as the primary A_R and A_L on the saved-score route. On the direct-inference branch, the
    recomputed endpoints are marked as such and the primary endpoints are shown separately.
- **Supplement:** every curve, with intervals and Monte Carlo errors.
- **Pre-stated expectations, which are not rules:**
  - aligned-trained and late-averaging runs: Δ(p) increases with p;
  - random-trained runs: |Δ(p)| < 0.02 at every p.
  - Monotonicity is not assumed. With independent assignment, AUROC mixes four score-distribution comparisons
    (positive and negative cases, each with an L or R partner). Non-monotone curves are reported as observed.

## Interpretation limits
- O2 quantifies dependence on the synthetic assembly policy at fixed weights. It does not estimate a clinical effect.
- It does not model surrogate matching on BI-RADS or lesion category.
- Results are conditional on this donor bank.
- The intervention changes how much of the cross-patient assembly depends on the target label, with all other inputs
  fixed. Δ(p) is reported with its uncertainty; a positive point estimate alone does not establish label dependence,
  and no result estimates a clinical fusion benefit.

## Outputs
`results/partial_matching/`:
- `batch_check.json`, written first;
- `masks_<task>.npz`, containing u, the seeds and the case keys;
- `<run>/curve.csv`;
- `bootstrap_draws_sha256.json`;
- `<run>/summary.json`, written last and atomically;
- environment records.

Scripts:
- `scripts/check_batch_independence.py` (batch check);
- `scripts/eval_partial_matching.py` (analysis). It refuses to run unless `batch_check.json` exists, and it implements
  the branch that the check selects.

## Deviations
Any departure is recorded in a section appended below, without editing the text above once frozen.

### Appended 2026-10-10 07:10: implementation and provenance notes (no change to estimands, branches or results)
1. **Implementation optimization (not an estimand change).**
   - The first run of `scripts/eval_partial_matching.py` computed each bootstrap draw's AUROC on concatenated rows. It
     was stopped after 3 of 40 runs (about 5 minutes per run).
   - The bootstrap now computes the identical quantity as a Mann–Whitney statistic weighted by patient multiplicity,
     with the same draws, acceptance rule and order. The script asserts equality with the concatenated-row AUROC for
     the first 20 draws at every p in every run, to 1e-12.
   - The 3 completed slow runs are preserved in `results/partial_matching_aborted_slow_20261010/`, together with the
     slow code block and `COMPARISON.json` (code SHA-256 values). Draw hashes and skip counts are identical, and the
     maximum difference over every estimate, Monte Carlo error and interval bound is 5.0e-16. The internal reviewer (2026-10-10 06:59)
     accepts this as an algebraically equivalent optimization.
2. **Precision label in the batch-check report.**
   - `results/partial_matching/batch_check.json` records "bfloat16 autocast" as a global environment field.
   - The late-averaging class is scored in float32, without autocast (`src/models/baselines/late_fusion.py`), both in
     its original cross-evaluation and in the check. The concat, trusted multi-view, opinion-fusion and MobileNetV3
     classes use bfloat16 autocast.
   - The original report is preserved unchanged. This note corrects its label. No rerun: the check compared each class
     under its original inference path, as the protocol requires.
3. **Batch-size-1 diagnostic.** It changed scores by up to 0.0114 (maximum 0.01135, MobileNetV3), and up to 0.0042
   for the Swin models. It is reported as a diagnostic only, as the protocol specifies; all re-scoring used the
   recorded batch size of 8.

### Appended 2026-10-10 08:34: clarification to note 3 above (the internal reviewer, 2026-10-10 08:22; no change to results)
- In note 3, "all re-scoring used the recorded batch size of 8" refers to the re-scoring of the batch-composition
  screen: the neighbour tests in all 10 checked runs.
- The batch-size-1 diagnostic named in the same note is the one exception. It was scored with batch size 1.
- The partial-matching endpoints were assembled from saved scores (the passing-screen branch) and involved no
  re-scoring.
