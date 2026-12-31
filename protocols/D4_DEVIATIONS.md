# D4: deviations from the frozen protocol (Paper1/D4_PROTOCOL.md)

Every departure from the protocol is listed here, across all six runs. First written 2026-10-07 for run 1. Corrected
2026-10-08 after the internal reviewer's round-6 review showed that the first version generalized from run 1 and gave an unverified
cause. Source: `results/d4/*_K50/summary.json`; table produced by `scripts/summarize_d4.py`.

## Deviation 1: the unimodal provenance check failed at score level in all six runs

The frozen protocol requires the standalone CBIS model's scores to reproduce its saved `test_predictions.npz`
"exactly". The evaluation script implemented this as a tolerance of 1e-6.

| Run | Max abs score difference | AUROC recomputed − saved | Score correlation |
|---|---|---|---|
| calcifications 2026 | 0.0149 | 0.000000 | 0.99998 |
| calcifications 2027 | 0.0068 | +0.000080 | 0.99999 |
| calcifications 2028 | 0.0081 | −0.000080 | 0.99999 |
| masses 2026 | 0.0123 | +0.000118 | 0.99998 |
| masses 2027 | 0.0081 | +0.000015 | 0.99999 |
| masses 2028 | 0.0150 | −0.000620 | 0.99998 |

Labels match row for row in all six. The fused-model provenance check (A_L against the training report, recomputed
in the same environment) and the disconnected-path invariance checks passed in all six.

**Cause: the software environment (confirmed 2026-10-09; see the last bullet).**
- **Different environments (verified).** The saved unimodal predictions were produced in July with the Microsoft
  Store Python user-site environment: torch 2.5.1+cu121, timm 0.9.16, numpy 1.26.4. July logs show that
  site-packages path. All D4 computations run in the project `.venv`: torch 2.9.1+cu130, timm 1.0.24, numpy 2.4.2,
  installed 5 Feb 2026 and unchanged since. This is also why `np.trapz` worked in July and fails now.
- **bfloat16 inference** may be sensitive to such library and kernel differences. This is a hypothesis, not yet a
  diagnosis.
- **Checkpoint and preprocessing identity is confirmed independently.** Full-precision recomputation of the CC/MLO
  single-view scores from the same `unimodal_s<seed>` checkpoints and the same processed images (unchanged since
  9 April 2026) reproduced the July full-precision scores within 5e-6 (`results/ccmlo_ids/report.json`).
- **Confirmation (2026-10-09 03:08–03:09).** `scripts/rescore_july_env.py` re-scored all six standalone models in
  the July interpreter (torch 2.5.1+cu121, cuDNN 9.1, timm 0.9.16, numpy 1.26.4), with the same checkpoints, images,
  bfloat16 autocast, batch size 16 and case order as the D4 function `unimodal_probs`. Every score matched the saved
  July predictions bit for bit: maximum absolute difference 0.0 and 2,112 of 2,112 test cases exact (326 × 3
  calcifications, 378 × 3 masses), labels matching in all six (`results/env_check/july_env_rescoring.json`).
  The score-level differences are therefore caused by the software environment change, not by the checkpoints,
  preprocessing or case order. Which library or kernel accounts for them was not isolated.

**Effect.** A_M enters only the "return to standalone" rule, and its AUROC differs from the saved value by at most
0.00062. D and the inflation verdicts do not use A_M.

## Deviation 2: Monte Carlo precision unmet in all six runs

- With K = 20 the Monte Carlo error of A_R was 0.0087 for the first run, above the 0.002 limit. As the protocol
  prescribes, K was raised to 50 for every run; the first run's K = 20 output is kept in
  `results/d4/cbis_calcs_s2026_K20/`.
- At K = 50 the error is 0.0038–0.0049 in all six runs, still above 0.002. The protocol has no further rule, so K = 50
  is reported as primary.
- The per-permutation AUROCs vary widely (0.48–0.65 in the first run). The small ultrasound test bank (63 images)
  may contribute; this has not been tested.
- The Monte Carlo error is reported separately from the fixed-map patient-bootstrap interval. It is more than 60 times
  smaller than the smallest D (0.0049 against 0.324). This was corrected on 2026-10-08 from "two orders of magnitude",
  which overstated it.

## Deviation 3: output folders renamed

Output folders are named `<task>_s<seed>_K<K>`. This is cosmetic.

## Correction of an earlier statement

On 2026-10-07 the summary script reported "checks: True" by combining only the fused-provenance and invariance
checks. The unimodal check was omitted from that column, so "all checks pass" was wrong. The script now prints every
check separately.
