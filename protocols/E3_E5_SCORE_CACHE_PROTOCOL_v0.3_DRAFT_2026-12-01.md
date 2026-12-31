# E3-E5 complete pair-score cache: protocol v0.3 (DRAFT, 1 Dec 2026; replaces v0.2, which is kept)

For the internal reviewer's static review. **A protocol only: no cache, map or estimator has been built or run.** It binds what is cached, how, how it is validated and how it is used. Its numbers, maps, representatives and probes are fixed here, before any outcome exists.
- **What changed from v0.1:** the corrections C1-C4 of the internal reviewer's review of 1 Dec 03:41, marked "(v0.2)".
- **What changed from v0.2:** the binding clarifications of the internal reviewer's review of 1 Dec 12:56, marked "(v0.3)". None adds an inference family or a call; the validation counts are unchanged.
  - **C6:** V5's standalone models are named with their training era (section 8, V5).
  - **V1:** the literal seed replaces "the first revision-era seed".
  - **V2:** "12 representative/type-task sets in total".
  - **C7:** V4's per-image and per-row vectors are listed, the six bypass vectors included.
  - **Section 9:** the accepted-draw digest's byte serialization is fixed.
- Sections 1-7 and 10 are unchanged.
- **Companions:** revision plan v0.6, cost manifest v0.4. Diff: `E3_E5_SCORE_CACHE_PROTOCOL_v0.2_to_v0.3_diff.txt`.

**Training eras (v0.3)**, used in the identities below:
- **historical:** a retained checkpoint trained for the submitted manuscript;
- **revision:** a fresh checkpoint of E1, E2 or the calcification replication.

The revision-era seeds are 2026, 2027 and 2028. E1's four seed-2026 mass runs (BUS-BRA concatenation and MobileNetV3, both rules) are E2's seed-2026 mass runs under the compatible-overlap plan (revision plan v0.6, section 3.2).

## 0. Scope and status of the path
- **Declared revision-era scoring path S1**, separate from:
  - E1's frozen evaluation (K = 50, the historical bfloat16 inference inside the run list);
  - all historical bfloat16 evaluations.
- S1 scores are never used to satisfy an old-path identity gate. Old and new scores are never combined in one contrast or one series.
- **Uses:**
  - E3: selected-occurrence shuffles;
  - E4: K = 500 random re-pairings, and partial matching;
  - E5a and E5b: reduced banks.
- It is a computational saving only: no new patients, banks or validation sets.
- Training era, scoring era and computation path are separate fields in every record and in the release manifest.

## 1. What S1 computes
A fixed model in evaluation mode with fixed preprocessing returns a score for an image pair.
- S1 stores the score of **every** cell of the Cartesian product (mammography test rows x ultrasound test-bank images) once, in a canonical layout. A map then reads its cells by lookup.
- **Two claims are kept apart.** A lookup equals its stored cell exactly. A stored cell need not be bitwise equal to a forward pass of the same pair in another batch layout or environment (PyTorch 2.9, numerical accuracy notes).
- Section 8 validates the second claim on a declared subset and states its coverage limits.

## 2. Output-mode map (every family; class index 1 = malignant)
| Mode ID | Family and checkpoint | Call (exactly) | Score | Pair-dependent |
|---|---|---|---|---|
| `fused_evid` | Swin concatenation, trusted multi-view (`build_model(name)`; BUSI or BUS-BRA bank) | `evid_f, evid_m, evid_u, extras = model(x_m, x_u)` | `evid_f["probs"][:, 1]` (evidential Dirichlet mean of the fused output) | yes |
| `fused_softmax` | MobileNetV3 concatenation (`MobileNetConcatCE`) | `logits = model(x_m, x_u)` | `softmax(logits.float(), dim=1)[:, 1]` (softmax, not evidential) | yes |
| `fv2_both` | opinion fusion v2 (`FusionModelV2`) | `model(x_m, x_u, regime="both")`, return item 0 | `item0["probs"][:, 1]` (both-input fused result) | yes |
| `fv2_nominal_mammo` | opinion fusion v2 | `model(x_m, x_u, regime="mammo", bypass_xattn=False)`, return item 0 | `item0["probs"][:, 1]`: **the D4 nominal mammography result** (as `scripts/eval_d4_repairing.py::fusion_probs`, 0A2B2656...) | yes |
| `fv2_absent` | opinion fusion v2 | `model(x_m, None, regime="mammo")`, return item 0 | `item0["probs"][:, 1]`: true absence control | no (per row) |
| `fv2_bypass` | opinion fusion v2 | `model(x_m, x_u, regime="mammo", bypass_xattn=True)`, return item 0 | `item0["probs"][:, 1]`: bypass control | scored per row with the matched donor; invariance checked (V3) |
| `standalone_m` | standalone mammography (`UnimodalModel`) | `evid, _ = model(x_m)` | `evid["probs"][:, 1]` | no (per row) |
| `standalone_u` | standalone ultrasound (`UnimodalModel`) | `evid, _ = model(x_u)` | `evid["probs"][:, 1]` | no (per bank image) |
| `late_avg` | late averaging (`LateFusionBaseline`) | separable | `(p_m + p_u) / 2` in float32 | lookup; validated directly against `LateFusionBaseline.predict` (V5, v0.2) |
| `partner_only` | the **independent** standalone ultrasound model | separable | `standalone_u` of the selected donor | lookup; validated directly (V5, v0.2) |

**Never used:**
- as the D4 endpoint, the raw mammography head `model(x_m, x_u, regime="both")[1]`;
- a generic bypass under `regime="both"`.

Each pair-dependent mode is a separate full forward pass.

## 3. Identity and complete coverage (per cache)
**Bound in a metadata record beside each array:**
- task, bank, training rule, seed, training era;
- the checkpoint's full SHA-256, the mode ID, the constructor configuration;
- code files and dependency versions, transform and normalization hashes;
- the content hash of every input image;
- the ordered row keys with labels and patient IDs;
- the ordered donor keys (global donor IDs) with labels.

**Checks before use:**
- one score per Cartesian cell; no missing, duplicated or extra identity;
- exact axis order;
- shape and dtype (float32);
- every score finite and within 0 to 1.

## 4. Canonical numerical path and layout
**Settings:**
- one fresh process per (checkpoint, mode);
- `model.eval()`, `torch.no_grad()`, no augmentation, test transforms;
- float32, **autocast off**;
- `cudnn.deterministic = True`, `cudnn.benchmark = False`;
- **TF32 off**: both switches off, float32 matmul precision "highest";
- every setting read back from the running process and recorded.

**Layout:**
- **Pair caches:** cells in row-major order over the flattened (rows x donors) sequence; **batch size 8**; the last batch short; no shuffling. Cell (r, d) has flat position r x B + d and batch floor((r x B + d) / 8).
- **Per-image caches:** test order, batch 8, the last batch short.

## 5. Lossless storage and lookups
- float32 arrays (no rounding, no float16), each with its metadata, both hashed.
- **Global donor IDs** = positions in the full original test bank in split order. For BUSI that is the 63 `split == "test"` rows of `busi_grouped_splits.csv` in file order, IDs 0..62; for BUS-BRA, the 193 test rows, IDs 0..192.
- **Row IDs** = positions of the mammography test rows (`final_split == "test"`) in split-file order: 326 calcification rows, 378 mass rows.
- A reduced bank is a set of allowed global IDs, never re-indexed positions.
- Lookups refuse out-of-range, missing or excluded IDs, and never clip, fill or wrap.

## 6. Maps, fixed now
| Map | Definition |
|---|---|
| `L_s` | `PseudoPairDataset(task, bank, "test", seed=s, pair_mode="aligned")` donor indices |
| `rand_s` (the random training rule's map) | the same with `pair_mode="random"`. It is the `own` map of a random-trained checkpoint, and an additional map for an aligned-only family |
| `R_k`, k = 1..500 | `numpy.random.RandomState(1000 + k).choice(B, n)`; k = 1..50 are the historical maps |
| `S_k`, k = 1..500 | `default_rng([20261130, t, s, k]).permutation(n)` applied to `L_s` (t = 0 calcifications, 1 masses) |
| Partial matching | masks `u_k = default_rng([20261009, t, k]).random(n)`, k = 1..500; grid {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0}; the cell is the `L_s` partner if `u_k < p`, else the `R_k` partner |
| E5a bank | the BUSI bank minus the three complete duplicate groups that contain the three candidate images (12 donors; 51 remain) |
| E5a three-image variant | minus the three candidate images only (60 remain) |
| **E5b folds (v0.2: numbering fixed)** | the 44 BUSI test groups (`group_id` of `busi_grouped_splits.csv`), **ordered by Python's `sorted()` of the group IDs**. Fold f (1..44) removes the f-th group. Every group is single-class, so every fold keeps both classes. Examples: fold 1 (2 images), fold 2 (3), fold 5 (9), fold 11 (2), fold 12 (1), fold 34 (1) |
| Reduced-bank `L` | the historical aligned call sequence applied to the allowed same-class pools |
| Reduced-bank `R_k` | `default_rng([20261130, t, bank_id, k]).choice(allowed global IDs, n)`; bank_id 1 = E5a, 2 = three-image variant, 100 + f = fold f |

The same targets are used in every condition. No map is regenerated, filtered or chosen after a result.

## 7. Failure handling
- Structural failures stop use of that cache.
- Partial caches and discrepancies are kept for review.
- There is no silent recomputation, no selective replacement of cells, no automatic batch-size fallback and no retry.
- Cache and direct scores from incompatible settings are never mixed in one contrast.

## 8. Validation (v0.2: per bank and per mode; representatives, probes and criterion fixed now)
**V0, synthetic fixtures (no model).** Uniquely coded cells and an independent oracle must catch each of these:
- transposed axes;
- shifted row IDs;
- wrong donor indexing after exclusion;
- missing or duplicated cells;
- a wrong mode or regime binding;
- a wrong checkpoint identity;
- forbidden donors;
- the AUROC of an averaged score vector in place of the mean of per-map AUROCs.

**V1, direct map-ordered inference against the cache.** **Six computation types** (v0.1's cost manifest wrongly said seven). Each type has one representative checkpoint per task, named now by planned run identity (experiment, family, task, bank, training rule, seed, training era); its SHA-256 is bound when it exists. **(v0.3) Every seed is literal**; the E2 rows are E2's own seed-2026 calcification trainings.

| Type (mode) | Bank | Calcification representative | Mass representative |
|---|---|---|---|
| Swin concatenation (`fused_evid`) | BUSI | revision era, calcification replication: `concat`, random rule, seed 2026 | revision era, E1: `concat`, random rule, seed 2026 |
| Swin trusted multi-view (`fused_evid`) | BUSI | revision era, calcification replication: `trusted_mv`, random rule, seed 2026 | revision era, E1: `trusted_mv`, random rule, seed 2026 |
| Opinion fusion, both inputs (`fv2_both`) | BUSI | historical `p1r_fusion_v2_s2026` (aligned; the only rule trained) | revision era, E1: `fusion_v2`, aligned, seed 2026 |
| Opinion fusion, D4 nominal (`fv2_nominal_mammo`) | BUSI | the same checkpoint as above | the same checkpoint as above |
| MobileNetV3 (`fused_softmax`) | BUSI | **revision era, E2: `mnv3_concat_ce`, random rule, seed 2026** | revision era, E1: `mnv3_concat_ce`, random rule, seed 2026 (E2's seed-2026 mass run under the compatible-overlap plan) |
| Swin concatenation (`fused_evid`) | BUS-BRA | **revision era, E2: BUS-BRA `concat`, random rule, seed 2026** | revision era, E1: BUS-BRA `concat`, random rule, seed 2026 (E2's seed-2026 mass run under the compatible-overlap plan) |

- A random-trained representative supports both its own map (`rand_s`) and `L_s`.
- The aligned-only opinion-fusion checkpoint is evaluated on `L_s` (its own map) and on `rand_s` as an additional map. No extra checkpoint is used.

**The maps (15):**
- **9 full-bank maps**, applied to every type on its own bank: `L_s`, `rand_s`, `R_1`..`R_5`, `S_1`, `S_2`.
- **6 BUSI reduced-bank maps**, applied to the five BUSI types only, because the BUS-BRA checkpoint cannot be evaluated on BUSI's donor IDs:
  - the E5a `L` and `R_1`;
  - the fold `L` maps of the **first group of each size in fold order**: fold 12 (size 1), fold 1 (size 2), fold 2 (size 3) and fold 5 (size 9).

So each task has **15 maps for each of the five BUSI types and 9 for the BUS-BRA type**: 84 map evaluations per task. The batches are the historical cross-evaluation's map-ordered batches of 8. All 44 fold maps and every other map pass the structural checks without inference.

**V2, layout probes.** These run for each (type, task) representative, the two opinion-fusion modes separately: **12 representative/type-task sets in total** (six types x two tasks; v0.3 wording, as the cost manifest already counted). Cases fixed now:
- (a) row 0 with donor 0, eight times in one batch;
- (b) row 1 with donor 1 at batch position 0, then at position 7, with neighbours rows 2-8 / donors 2-8 in the remaining positions;
- (c) the first canonical batch (flat cells 0-7) in reversed order;
- (d) the cache's terminal short batch, recomputed as its own batch.

Every probed cell is compared with its cache cell.

**V3, bypass (`fv2_bypass`), per opinion-fusion representative and task.** Five donor assignments are fixed now: donor IDs (row + j x 7) mod B for j = 0..4.
- Each assignment's **full target-row vector** (length n) must equal the matched-donor bypass vector.
- **The bypass vector must equal the true-absence vector (`fv2_absent`)**, the counterpart of D4's disconnected-path relation.

**V4, same-layout repeat (a sampled check; it does not prove the absence of inference state).**
- **Pair caches:** for each cache, rows 0, floor(n/2) and n-1. The repeat recomputes **the original canonical flat batches that contain each row's cells**, from batch floor(r x B / 8) to floor((r x B + B - 1) / 8), with their original neighbouring cells. It then compares that row's cells **bitwise**.
- **Per-image and per-row vectors (v0.3, C7): 25 in all.**
  - **19 per-image caches:** six standalone mammography (three seeds x two tasks), six opinion-fusion true-absence (`fv2_absent`; three seeds x two tasks), three BUSI ultrasound and four BUS-BRA ultrasound (three revision-era and one historical).
  - **Six matched-donor bypass vectors** (`fv2_bypass`; three seeds x two tasks), each scored per row with its matched donor.
  - For each vector of length N, with nb = ceil(N / 8) canonical batches, the batches 0, floor(nb / 2) and nb - 1 are recomputed and compared bitwise: at most 25 x 3 x 8 = 600 image forwards.
  - **A bypass repeat keeps the same matched donors and the original row batches.**

**V5 (new, C2), direct validation of the separable paths, on both banks.** Both tasks, maps `L_s` and `R_1` (s = 2026).
- **Late averaging:** `LateFusionBaseline.predict` on the **ordered map stream** (map-ordered batches of 8, float32, autocast off: the declared arithmetic) against `(p_m + p_u)/2` from the per-image caches, occurrence by occurrence.
- **Partner-only:** the independent ultrasound model scored on the ordered donor stream, against its per-image cache.

**V5 representatives (v0.3, C6), named with their training era; SHA-256 bound when each exists:**

| Role | Bank | Identity |
|---|---|---|
| ultrasound standalone | BUSI | **historical, retained:** grouped-BUSI ultrasound, seed 2026, `checkpoints/p1r_unimodal_s2026/busi_grouped` |
| ultrasound standalone | BUS-BRA | **revision era, E2:** BUS-BRA ultrasound standalone, seed 2026 (the first fresh E2 BUS-BRA ultrasound model under the compatible-overlap plan) |
| mammography standalone, calcifications | both | **historical, retained:** `checkpoints/unimodal_s2026/cbis_calcs`, seed 2026 |
| mammography standalone, masses | both | **revision era, E1 (corrected crops):** `checkpoints/unimodal_s2026/cbis_masses` in E1's run folder, seed 2026 |

- Late averaging pairs each task's mammography model with the bank's ultrasound model. Partner-only uses the bank's ultrasound model.
- **Not a V5 representative:** the historical BUS-BRA ultrasound model `p1r_busbra_unimodal_s2026`. It keeps its own per-image cache (one of the four BUS-BRA ultrasound caches) and the separately labelled historical bridge below. It is never substituted for the revision-era model.
- Using both eras as V5 representatives would be an extension. It is not planned; if wanted, it would be declared and recounted before execution.
- The V5 count is unchanged: 8,448 image forwards.

Separability alone is not assumed to give numerical agreement: in the stream, a per-image score has other batch neighbours.

**Criterion (fixed now, for V1, V2, V3 and V5).**
- **Every compared score** must be within an absolute difference of 1e-6.
- **Where a complete labelled comparison vector exists** (V1 and V5 maps): no changed positive-negative ordering, and no created or broken tie.
- Reported: per-map AUROC differences, threshold decisions at `score >= 0.5`, exact-equality counts, and maximum and mean absolute differences.
- V4 requires bitwise equality.
- A failure is kept and reviewed. It is not retried, and no criterion is substituted after the result.

**Coverage limit.** Sampled checks do not prove bitwise equivalence for every map or layout. The canonical cached path is the scientific endpoint; the direct checks document its numerical sensitivity.

**Historical bridge (separate, not a correctness condition):**
- For retained historical checkpoints, S1 lookups of the historical maps are compared with the saved bfloat16 scores and reported as computational differences, never required to be equal.
- A fresh corrected-mass model is not an identity bridge to an old one.

## 9. Estimators (v0.2: complete specification)
**Per-map AUROC:** Mann-Whitney with ties counted one half, vectorized, tested against `sklearn.metrics.roc_auc_score` on fixtures with ties (within 1e-12).

**Policy values:**
- the mean over maps of per-map AUROCs;
- the contrasts D = A_L - mean A_R (E4), D_S = A_L - mean A_S (E3), and the reduced-bank analogues;
- partial matching A(p) and Delta(p) = A(p) - A(0) over the full grid.

**Monte Carlo error:**
- **MCSE = SD over the K per-map values with ddof = 1, divided by the square root of K.**
- Paired contrasts sharing maps use the paired per-map differences.
- Contrasts of unpaired map sets combine their MCSEs as the square root of the sum of squares.
- Any residual exceedance of 0.002 is reported, not used as a gate.

**Patient-cluster bootstrap (as the historical code):**
- patients = `numpy.unique` of the patient IDs (sorted string order);
- each draw = `rng.choice(patients, len(patients))` with replacement, from one `numpy.random.default_rng(20261007)` stream;
- the rows of each drawn patient taken in ascending row order, concatenated in draw order;
- a single-class draw is skipped and counted;
- 5,000 accepted draws;
- **the SHA-256 of the accepted draws** recorded, with a fixed serialization (v0.3):
  - each accepted draw becomes its index array: the drawn patients' positions in the sorted patient array, `numpy.searchsorted(patients, drawn)` (exact, because the patient IDs are unique and sorted), in draw order, of length P (the number of patients);
  - each array is converted to little-endian 64-bit integers (`numpy.dtype("<i8")`, C order), whatever the platform's byte order;
  - the digest is SHA-256 over the concatenated bytes of the 5,000 accepted arrays in acceptance order, with no header or separator (5,000 x P x 8 bytes);
  - recorded beside it: P, the number of accepted draws, the number of skipped single-class draws, the dtype string `<i8`, and the sorted patient list;
- **the same accepted draws** for every compared condition of one model and task;
- percentile intervals by `numpy.quantile` at 0.025 and 0.975 (default linear method);
- conditional on the fitted models, the bank and the maps.

**Which outputs carry intervals (fixed now):**
- E4: A_R and D for every eligible output.
- E3: A_S and D_S.
- E5a (both variants): A_L, A_R and D for the minimum coverage (partner-only and late-averaging controls; Swin concatenation and trusted multi-view, both rules, both tasks).
- **The K = 500 partial-matching curves (v0.2):** the endpoints p = 0 (A_R, interval as above) and p = 1 (A_L). **The interior points and their paired changes Delta(p) are descriptive point estimates with MCSE only, no intervals.**
  - The existing K = 50 curves and intervals stay on their frozen path. Old-path intervals are never attached to new-path points.
- **E5b (v0.2):** for each fold f, the reported contrast is **D_full - D_fold(f)**, the change in the full-bank D when group f is omitted. Its MC uncertainty is the square root of MCSE_full^2 + MCSE_fold(f)^2 (the fold's R_k maps differ from the full bank's).
  - Also reported: the range over the 44 folds and **the largest signed change, a descriptive influence summary, not a confidence bound and not an independent cohort.**
  - No intervals.

Nothing is added or removed after seeing results or run times.

**Independent estimator check:** a small hand-computable fixture (two patients with several rows, ties). The mean-of-AUROCs, contrasts, MCSE and common-resample bootstrap (including the draw digest) are checked against an independent plain implementation.

## 10. Archive representation
- Each cache array with its metadata.
- Every map array with its definition, seeds and sharing table.
- The validation evidence.
- The estimator outputs with their bootstrap seeds, patient lists and accepted-draw digests.

Per-map score vectors are reconstructible as `cache[rows, map]` and are not materialized. All files are hashed and listed in the run-to-artifact manifest.
