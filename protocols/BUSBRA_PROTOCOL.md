# Second ultrasound source (O3, BUS-BRA): protocol

**Status: FROZEN 2026-10-10 13:59 (v2).** Author approval of the interpretation rules, the freeze and the run:
2026-10-10 13:59. The internal reviewer: scientific specification 2026-10-10 00:27 and 08:22; technical clearance 13:49. Reviewed
SHA-256 c2e7a7861368e152ee0ac6486e242912c264d0644e61503bc36cd7bccbced7ec; only this status block changed at freeze
(`Paper1/FREEZE_RECORD.md`). Any later change is a deviation, appended under Deviations.
- v1 was revised after the internal reviewer's review of 2026-10-10 00:00:
  - fold wording and exact counts;
  - the preprocessing contract;
  - the ultrasound benchmark as a flag, not an exclusion;
  - separate verdicts for concat and late averaging;
  - "negligible" defined as equivalence;
  - an explicit provenance tolerance;
  - output separation and an executable manifest.
- The protocol freezes before any BUS-BRA training. The run script `scripts/p1r_busbra.ps1` refuses to start until
  this header reads "FROZEN".
- The author approved O3 as optional and gated (the project's decision log, not released; 2026-10-09). The gate gave a
  qualified pass: `Paper1/BUSBRA_GATE.md`.

**Kind of analysis.** A secondary replication with a different ultrasound donor source, specified after the primary
results were known.
- One seed.
- The scope is fixed here. No runs, seeds, folds or models are added or replaced after the results are seen, and there
  is no test-driven tuning.

**Question.** Does the aligned/random pattern of the cross-evaluation hold when the partner images come from a second,
independently collected ultrasound dataset?

## Data
- **Source.** BUS-BRA, Zenodo 8231412, CC BY 4.0, MD5 verified (1,875 images, 1,064 Cases).
- **Label.** `Pathology` (malignant = 1). BI-RADS is not used.
- **Split (fixed before any outcome).** We use the dataset's official outer-fold assignments in `10-fold-cv.csv`, with
  our prespecified choice: kFold 1 is test, kFold 2 is validation, and kFolds 3–10 are training.
  - The dataset's `valid_1..valid_10` columns are not used, so this does not reproduce the authors' own validation
    procedure.
  - Splits are Case-disjoint (verified). Case is used as the patient grouping key.

| Split | Images: benign / malignant | Cases: benign / malignant | Images / Cases |
|---|---:|---:|---:|
| Test (fold 1) | 129 / 64 | 72 / 34 | 193 / 106 |
| Validation (fold 2) | 130 / 63 | 73 / 34 | 193 / 107 |
| Train (folds 3–10) | 1,009 / 480 | 577 / 274 | 1,489 / 851 |

- **Preprocessing.** `src/data/preprocess_busbra.py`, already run; report in `data/processed/busbra/preprocess_report.json`.
  - It uses the BUSI pipeline: the tight bounding box of the lesion mask `Masks/mask_<ID without "bus_">.png`
    (threshold 127), padded by 10% per side and clipped, then cropped, resized to 384 × 384 (bilinear) and converted
    to grayscale.
  - Normalisation comes from the training split only (mean 0.328822, std 0.183217).
  - **Contract**, asserted and passed:
    - every ID has one fold assignment, one image and one mask;
    - each mask has the image's geometry and a non-empty foreground;
    - one output per input, with unique file names;
    - the Case sets of train, validation and test are disjoint;
    - pathology agrees between the two CSVs.
  - `data/splits/busbra_splits.csv` has SHA-256 215149fd63dd6df5db84c75b0cbd9766a127920866c8ac71f0cd17cd7f65f61c.
  - The dataset config `busbra` is in `src/data/datasets.py`.

## Runs (fixed; seed 2026; five trainings)
1. **BUS-BRA unimodal model.** `train_unimodal.py --dataset busbra`, with the BUSI model's settings: up to 45
   fine-tuning epochs after 5 with the encoder frozen, patience 12, batch 16. Saved to
   `checkpoints/p1r_busbra_unimodal_s2026/`.
2. **Concatenation**, label-matched training, on calcifications and on masses. Saved to
   `checkpoints/p1r_busbra_aligned_s2026/`.
3. **Concatenation**, label-independent training (`--random_us`), on calcifications and on masses. Saved to
   `checkpoints/p1r_busbra_random_s2026/`.
   - Runs 2 and 3 use `train_baselines.py --batch_size 8`, with the other settings as in the cross-evaluation.
   - Within a task, both rules start from identical initial weights.
4. **Late averaging** on both tasks (no training): the CBIS model `checkpoints/unimodal_s2026/<task>` plus the BUS-BRA
   unimodal model.

Weights are kept for every run. Exact commands are in `scripts/busbra_queue.py`, run through the wrapper
`scripts/p1r_busbra.ps1`. The queue fails closed. Its engine is tested by `scripts/test_busbra_queue.py`, and the
real plan's validators by `scripts/test_busbra_artifacts.py` (a complete artifact set, malformed variants, and real
archived outputs of the primary analysis).
- Before anything is written, the environment (package versions, CUDA, GPU) is probed. A probe error or a missing
  CUDA device stops the queue.
- At first start it writes `results/busbra_run_manifest.json` atomically: every command, plus the SHA-256 of the
  protocol, the split, normalisation stats, preprocessing report, processed images (one tree hash), CBIS splits,
  stats and checkpoints, and all code under `src/` and the scripts run; plus the environment.
- On restart, any drift in inputs, environment or commands, or an unreadable or malformed manifest, stops the queue.
- A step is skipped only when all of its artifacts validate:
  - run identity and typed result fields, including the validity flag, which may legitimately be false;
  - every prediction array loaded without pickle, with consistent lengths, finite scores and labels in split order;
    for the ultrasound model, file names and Case are checked per key;
  - the cross-evaluation tables' columns, rows, case coverage and partner images, with A_L, A_R and A_M recomputed
    from the saved scores;
  - weight files that are complete archives (checked without loading a model).
- An invalid completion marker, a failed or unstartable step, or any operational error stops the queue with status
  INCOMPLETE. COMPLETE requires every planned artifact to validate. The status file always describes the latest
  invocation, so an earlier COMPLETE cannot survive a later failure.

## Evaluation: six cross-evaluation cells
The six cells are concat aligned × 2 tasks, concat random × 2 tasks, and late averaging × 2 tasks.
- **Conditions.** As in `Paper1/CROSSEVAL_PROTOCOL.md`:
  - L: `PseudoPairDataset` aligned, seed 2026;
  - R_k, k = 1..50: `RandomState(1000 + k)` over the 193-image BUS-BRA test bank;
  - C: `RandomState(999)`.
  - Pairing maps are archived at run time.
- **Estimands.**
  - A_L, A_R, D, A_C, A_M (the standalone CBIS model of seed 2026), and A_R − A_M.
  - Patient-cluster bootstrap over mammography patients (5,000 replicates, `default_rng(20261007)`), with percentile
    95% and 90% intervals.
  - The Monte Carlo error of A_R is reported.
  - The bootstrap is conditional on the image-level BUS-BRA donor bank.
- **Provenance.** The own-rule AUROC must match the training-time report within the existing tolerance of 1e-6. The
  actual difference is reported.
  - A failure sets `valid_for_interpretation: false`, and that cell is not interpreted.
  - The tolerance is never widened after results.
- **Unrelated-partner control.** `eval_leakage_control.py --us busbra` takes its maps and mammography scores from the
  BUS-BRA late-averaging archives and the BUS-BRA unimodal scores, joined on case and file name, with label and Case
  checked per file name. It writes `results/leakage_control_busbra/`.
- **Separation.**
  - Results go to `results/crosspair/<model>_<task>_s2026_<rule>_busbra_K50/`. Every summary records `us`.
  - The evaluators refuse to overwrite existing summaries.
  - The manuscript's primary tables select the BUSI manifest explicitly and keep their duplicate and missing-run
    assertions. O3 is reported separately.

## Competence (fixed before training)
- **Concat runs.** Own-rule test AUROC at least 0.65. A run below this did not meet the prespecified competence
  criterion; it is marked non-valid for interpretation and reported in full.
- **BUS-BRA unimodal model.**
  - Its test AUROC is reported with a Case-clustered bootstrap interval (2,000 replicates over test Cases,
    `default_rng(20261010)`; `scripts/busbra_us_competence.py`).
  - 0.80 is a **declared operational benchmark**, reported as met or not met. It is not a boundary between
    successful and failed training, and nothing is excluded for falling below it.
  - A weak ultrasound model qualifies the late-averaging and partner-only results. It does not affect otherwise
    competent concat runs.

## Interpretation (0.02 audit margin; verdicts per component)
**Trained replication (concat):**

| Outcome | Interpretation |
|---|---|
| Aligned lower 95% bound of D > 0.02 on both tasks | Material label-matched inflation replicates with a second ultrasound source |
| In addition, both random-trained 90% intervals of D inside (−0.02, +0.02) | The full aligned/random pattern replicates |
| Competent aligned runs with both 90% intervals of D inside (−0.02, +0.02) | The effect did not replicate with this source (equivalence within the margin); the paper's claim is narrowed accordingly |
| Aligned upper 95% bound of D < −0.02 | A reverse effect, reported as its own outcome |
| Anything else (one task only, intervals crossing a threshold, non-valid runs) | Partial or inconclusive; every cell is reported |

**No-training control (late averaging):** the same D rules are reported separately. They are not a prerequisite for
the concat verdict.

**Partner-only control:** reported descriptively.

- Matching the BUSI effect sizes is not required.
- One seed adds source breadth, not seed robustness.
- Wide intervals are reported as inconclusive, not as evidence of no effect.

## Deviations
Any departure is recorded in a section appended below, without editing the text above once frozen.

### Appended 2026-12-24 in this public copy: seeds 2027 and 2028, and repeated seed-2026 runs
This entry was written after the runs. The protocol above set one seed and excluded adding or replacing runs after the
results were seen. During the revision of the paper, seeds 2027 and 2028 were added and the seed-2026 runs were repeated.
This is a departure from the protocol. `SEED_EXTENSION_RECORD.md` gives the reason, the dates and the runs. The text above
this entry is unchanged by it.
