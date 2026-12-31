# Backbone and head robustness check: protocol (frozen 2026-10-08, before any run)

**Status.** A prospectively specified secondary check, written after the primary results were observed. It is not
the preregistration of an unseen hypothesis.

**Agreed by.** the assistant and the internal reviewer (round 7; its record is not released); the author asked for it.

**Question.** Does the pairing sensitivity seen with Swin-T and evidential heads also appear in a conventional CNN
pipeline with a standard softmax head? The check changes the backbone and the head together. A positive result
therefore shows only that the Swin/evidential machinery is not necessary. It cannot separate a backbone effect from a
head effect, and no factorial architecture study will be added. MobileNetV3 is a family-level link to the documented
example (which used MobileNet), not a replication of it. No composite images.

## Model
- **Encoders.** Two separate encoders, one per modality: torchvision MobileNetV3-Large with the pinned weights
  `MobileNet_V3_Large_Weights.IMAGENET1K_V2`.
- **Features.** Each encoder's final convolutional features are global-average-pooled (960 per modality) and the two
  vectors are concatenated (1,920).
- **Head.** Dropout 0.2, then a linear layer to two logits. Prediction is the softmax probability of the malignant
  class.
- **Loss.** Fused cross-entropy with the same class weights as the audit baselines, computed from the mammography
  training set. No evidential regularizer, reliability gate or auxiliary losses.

## Data and preprocessing (unchanged from the audit)
- **Images.** The same CBIS-DDSM crops and the frozen duplicate-grouped BUSI split (`busi_grouped`). Input
  384 × 384 pixels, the grayscale channel repeated three times.
- **Normalization.** The audit's per-dataset statistics, not the ImageNet ones. This departure from the pretrained
  transforms is documented.
- **Augmentation.** As in the audit training.

## Training (fixed)
- **Settings.** AdamW (encoder learning rate 5e-5, head 2e-4, weight decay 1e-4); three warm-up epochs then cosine;
  at most 40 epochs; batch size 8; bfloat16 autocast. Early stopping on validation AUROC (patience 12) under each
  run's own validation pairing rule.
- **Runs.** Seed 2026 only. Within each task, the aligned run and the random run start from identical initial
  weights (same seed set before model construction) and differ only in the pairing rule. No test-driven tuning, and
  no extra seeds chosen after inspection.
- **Four runs.** {calcifications, masses} × {aligned, random}.

## Evaluation (as in `Paper1/CROSSEVAL_PROTOCOL.md`)
- **Conditions.** L, the same 50 label-independent maps R_k (`RandomState(1000 + k)`), and C. Own-rule provenance
  must reproduce the training-time test AUROC; a failure is reported as a deviation.
- **Statistics.** K = 50; patient-cluster bootstrap (5,000 replicates, `default_rng(20261007)`); percentile
  intervals. The Monte Carlo error of A_R is reported even if it exceeds 0.002.
- **Reference A_M.** The existing Swin-T unimodal mammography model, reported only as a cross-architecture reference,
  not a matched MobileNet baseline. No MobileNet unimodal models are trained.
- **Saved outputs.** Ordered case and donor IDs, all per-condition scores, checkpoints, logs and the software
  environment (torch, torchvision and CUDA versions).

## Competence threshold (fixed in advance)
A run counts as competently trained if its own-rule test AUROC is at least 0.65. A non-competent run is reported as
failed training and is not used as evidence either way. Near-chance predictors with D ≈ 0 say nothing about
robustness.

## Interpretation (0.02 audit margin, as in the primary analyses)

| Outcome | Interpretation |
|---|---|
| Aligned-trained lower 95% CI for D > 0.02 on both tasks | Material pairing sensitivity extends to this alternative pipeline |
| In addition, random-trained 90% CI for D wholly inside ±0.02 on both tasks | The full qualitative aligned / random pattern is replicated |
| Only one task meets the rule, intervals overlap the thresholds, or training is not competent | Partial support / inconclusive / failed training. Every run is reported |
| Competently trained aligned models show negligible D | The material effect did not generalize to this configuration; the paper's claim is narrowed accordingly |

- Learning curves and A_L / A_R are reported for every run.
- Counter-class reversal is diagnostic, not a success requirement.
- Matching Swin's effect size, or A_R ≈ A_M, is not required.
- One seed adds configuration breadth, not seed robustness.

## Timing
After the main queue finishes and after the July-environment re-scoring.
