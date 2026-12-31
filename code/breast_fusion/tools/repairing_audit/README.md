# repairing_audit

A fixed-model re-pairing test for multimodal models that were evaluated on **cross-patient** inputs, such as a mammogram from one woman paired with an ultrasound image from another. It accompanies the article "Label Leakage in Multimodal Mammography–Ultrasound Fusion: A Controlled Audit of Label-Matched Cross-Patient Test Pairing" (citation: `README.md` in the main folder of the package).

It needs only NumPy.

## What it measures

Keep the trained model and the test cases fixed, and change only how each case's partner is chosen:

| Quantity | Meaning |
|---|---|
| A_L | AUROC with the partners of the evaluation that you want to test, for example partners chosen to have the same label |
| A_R | mean AUROC over K label-independent re-pairings (partners drawn without use of the label) |
| D = A_L − A_R | how much of the measured performance depends on the choice of the partners |

The tool reports D with patient-cluster bootstrap intervals, the Monte Carlo error of A_R, and a verdict with a margin (default 0.02 AUROC):

- **material inflation:** the lower 95% bound of D is above the margin;
- **no material inflation:** the 90% interval of D lies inside (−margin, +margin);
- **inconclusive:** anything else.

An optional second analysis (`partial_matching`) mixes the two pairings case by case with probability p.

## Use

From this folder:

```bash
python -m repairing_audit scores.csv > report.json              # the test
python -m repairing_audit scores.csv --partial > report.json    # with the partial-matching curve
```

`scores.csv` has one row for each test case:

| Column | Content |
|---|---|
| `label` | 0 or 1, the reference label of the case |
| `patient_id` | patient identifier; cases of one patient are resampled together |
| `L` | score of the model with the partner of your evaluation |
| `R1` … `RK` | scores under K label-independent re-pairings (K ≥ 2; 50 in the paper) |

Options change the column names, the margin and the number of draws (`python -m repairing_audit --help`).

In Python, you can also build the pairings and score them with your own function:

```python
from repairing_audit import repairing_audit, label_matched_map, label_independent_maps, score_maps

matched = label_matched_map(case_labels, partner_labels, seed=2026)
maps = label_independent_maps(n_cases, n_partners, K=50)
s_L, s_R = score_maps(my_score_pairs, case_keys, partner_keys, matched, maps)
report = repairing_audit(case_labels, patient_ids, s_L, s_R)
```

`my_score_pairs(case_keys, partner_keys)` must return one finite score for each pair. Score with the batch size and the settings of your original evaluation: in the paper, a batch size of one changed single scores by up to 0.0134.

## How to read the result

- A positive D shows that the measured performance depends on which partner each test case receives.
- It indicates **label leakage** only if the choice of the partners used the label of the test case, or other information that is not available when the model is used. How the test inputs were built shows whether this is so; the tool measures the size of the effect.
- With **genuine** pairs (same patient), re-pairing also removes real information. A positive D is then expected and is no evidence of leakage.
- A D near zero does not by itself show that there was no inflation. "No material inflation" needs the 90% interval inside the margin. Even then, it does not show that the model is useful, and it does not justify a test set that was built with the label.
- The intervals hold for the fitted model, the partner images and the drawn re-pairings. They do not include uncertainty from training or from the choice of the partner images.
- `partial_matching` assumes that the score of a case does not depend on the other cases in the same batch. Check this for your model before you mix saved scores. In the paper, a check of 10 representative models at batch size 8 found changes of about 3×10⁻⁸ at most and no changed order; this says nothing about other models. With a batch size of one, single scores changed by up to 0.0134.

## Method and checks of the input

- **Bootstrap:** patients sorted by `np.unique`; each draw is `np.random.default_rng(seed).choice(n_patients, n_patients)`, with every image of a drawn patient; draws with only one class are skipped; 5,000 accepted draws.
- **AUROC:** computed exactly as a Mann–Whitney statistic, weighted by how often a patient was drawn.
- **Report:** it includes a SHA-256 of the draws, so that two analyses can be checked for identical resamples.
- **Input that is refused before any estimate:**
  - labels other than exactly 0 or 1 (0.9 is refused, never rounded);
  - scores that are not finite, or that do not fit the labels in number;
  - patient identifiers that are empty, or that are neither all strings nor all whole numbers, because a conversion could merge different patients (for example 1 and "1"). The tool sees mixed types only in a NumPy array of dtype `object`. NumPy turns a plain list such as `[1, "1"]`, or strings with a missing value (`nan`), into strings before the check, so pass identifiers that are complete and already of one type;
  - a partial-matching grid that is not finite, strictly increasing, within [0, 1] and starting at 0;
  - K below 2, a number of draws that is not a positive whole number, or a margin that is not a finite positive number.

**Tests:** `python tests/test_repairing_audit.py`. They check the arithmetic and the decision rules on simulated data, and that wrong input is refused. One more test compares the tool with one run of the study. It is skipped here, because it needs result files that are not in this package. If `results/crosspair/concat_cbis_calcs_s2026_aligned_K50/` holds a run of your own, the test compares the tool with that run, although it prints "published". With these files, the tool gave the saved summary and partial-matching curve of that run within 10⁻¹² and the same pairing maps. Other runs were not compared.

## Reporting checklist for studies that pair modalities across patients

1. State whether each multimodal input comes from one patient or from different patients, and whether building the test inputs used the test case's label or other information unavailable at inference.
2. Split each source dataset before forming pairs, and describe the controls for patients and duplicates, including missing identifiers.
3. Keep the ordered case and partner lists, the pairing maps, the seeds, the sampling rule, and the model and environment identity, and check that the reported score can be reproduced.
4. Hold the test cases, the model, the preprocessing and the output fixed. Report A_L, A_R (the mean of per-map AUROCs), D, patient-clustered intervals and, separately, the Monte Carlo error.
5. State the margin, the number of re-pairings, how single-class resamples were handled, and which sources of uncertainty the intervals exclude. Do not read a non-significant D as equivalence.
6. Report a single-modality model on the same test cases. For cross-patient label pairing, also report the partner-only control: a model that sees only the partner, evaluated against the case's label. Identify architectures that are not matched to the fused model, and any absent-input interventions.
7. Release scores, maps, commands and deviations, within the data licences, and say which artifacts were reconstructed later or are missing.

Version 0.1.1. License: MIT (`LICENSE` in the main folder of the package).
