# D4 protocol: fixed-model ultrasound re-pairing test (frozen 2026-10-07)

Written and frozen before any D4 result was seen. The first D4 model
(`checkpoints/p1r_fusion_v2_s2026/cbis_calcs+busi_grouped`) was still training when this file was written.
Interpretation rules follow the internal reviewer's round-3 proposal (D4; the reply is not released), agreed in round 4.
Any deviation will be reported as a deviation.

This is prospective registration of a new analysis after earlier findings (the July results of earlier work; the original names that work by an internal project label), not of an
unseen hypothesis.

## Model and output under test
- **Architecture:** `FusionModelV2` (`src/models/fusion_model_v2.py`), trained by `train_fusion_v2.py` with the July
  default settings. Training pairs are class-aligned (`pair_mode="aligned"`), with mammography from CBIS-DDSM and
  ultrasound from `busi_grouped`.
- **Output tested:** the fused malignancy probability under `regime="mammo"`, the output previously described as
  mammography-only. Evaluation uses bfloat16 autocast, as in training.
- **Provenance check:** under the original pairing this output must reproduce the training script's reported "mammo"
  AUROC to within 1e-6. If it does not, the evaluation stops and the mismatch is reported.

## Test cases and conditions
- **Cases:** the CBIS-DDSM test images of the task (calcifications: 326 images). Each is paired with one image from
  the `busi_grouped` test bank (63 images).
- **L, original label-matched pairing:** the test pairs built by `PseudoPairDataset(split="test", seed=<training
  seed>, pair_mode="aligned")`.
- **R_k, label-independent, k = 1..20:** each ultrasound is drawn uniformly from the whole bank, independent of the
  label, using `numpy.random.RandomState(1000 + k)`.
- **C, counter-class:** the ultrasound is drawn from the opposite class (`RandomState(999)`). Diagnostic only; never
  a performance claim.
- **Z, zeroed:** the ultrasound input is all zeros. A corruption control.
- **N, absent:** `x_u=None`, so the ultrasound encoder and every cross-modal route are skipped.
- **B_L and B_R1, bypass:** cross-attention is bypassed (`bypass_xattn=True`) with the L and R_1 pairs.
- **A_M, comparator:** the standalone CBIS unimodal model of the same seed (`checkpoints/unimodal_s<seed>/<task>`) on
  the same cases. Its scores must reproduce the saved `test_predictions.npz` exactly; this also establishes case
  identity for that file.
- All pairing maps are saved.

## Estimands
- A_L = AUROC under L.
- A_R = the mean over k of the AUROC under R_k. Average AUROCs, not predictions.
- D = A_L − A_R.
- A_M = the standalone mammography AUROC on the same cases.
- A_R − A_M.

## Inference
- **Patient-cluster bootstrap:** 5,000 replicates, `numpy.random.default_rng(20261007)`. Resample CBIS `patient_id`
  with replacement, keeping all images of a sampled patient. The same resample is used for every condition within a
  replicate.
- **Single-class replicates** are discarded and counted.
- **Intervals:** percentile 95% and 90%.
- **What the intervals cover:** they are conditional on the fitted model, the `busi_grouped` test bank and the saved
  pairing maps. They exclude ultrasound-bank selection, model-development uncertainty and the earlier inspection of
  the CBIS test set.
- **Monte Carlo error of A_R:** SD over k of the AUROCs, divided by √K. If it exceeds 0.002, K is raised to 50 and
  this is reported.

## Decision rules (audit margin 0.02; a proposed audit margin, not a clinical threshold)

| Result | Interpretation |
|---|---|
| p under L differs from p under R_1 by more than 1e-6 for some case | The output depends on the ultrasound at inference. It must also hold that N and B_L agree, and B_L and B_R1 agree, within 1e-6. |
| 95% CI for D lies above 0 | Label-associated AUROC inflation in this fitted model. |
| Lower 95% bound of D exceeds 0.02 | Materially sized inflation, under the audit margin. |
| 90% CI for D lies wholly inside ±0.02 | Evidence against inflation of that size. This does not erase structural dependence. |
| Neither | Inconclusive. |
| 90% CI for A_R − A_M lies inside ±0.02 | Supports a return to standalone performance. Failure does not refute leakage. |

## Replications
Calcifications seeds 2027 and 2028, and masses seeds 2026–2028, are run whatever the seed-2026 result is. Results
are reported per seed. A seed average may be reported descriptively; three seeds do not triple the patient count.
The `regime="both"` output is reported for context only and is not part of any decision.
