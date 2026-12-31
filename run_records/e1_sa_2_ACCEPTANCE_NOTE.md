# e1_sa_2: acceptance and limitations note (internal review of 8 Dec 2026)

Written 2026-12-08T16:16:48+03:00 by the assistant, BESIDE the records. The `e1_sa_2` directory, its SHA-256 list and its final status are
unchanged.

## What was accepted
- **The review:** internal review record of 8 Dec 2026 (not released). It decided to retain the outcome and to
  accept the numerical extraction with a bounded schema exception.
- **The records:**
  - `v2/e1_sa_records/e1_sa_2` (records list `e1_sa_2_SHA256.txt` 23EE6D34B6336F5E7718EFB0182D179D2409AE53CCC178D26E3FED5287E3D3EE, 866 files rehashed by the reviewer);
  - `outcome.json` 9219A8C268056A7C6CA7D0706CC0353A29E12E2FC349BF7B7B0C8D6866FBF089, outside the list by design.
- **The run's status stays SA NOT COMPLETE (51 findings).** It is never to be replaced by PASS or SA COMPLETE.
- **Accepted:** the source-bound numerical extraction and the generated numerical tables and macros, as an evidence
  source for T7, within the declared E1 K = 50 analysis:
  - 110 observations and 984 field rows;
  - 554 printed-cell comparisons agreeing and 430 fields not printed;
  - 520 K-applicable field rows with K = 50 in both sources;
  - 70 changed and 149 unchanged macros.

  These are consistency checks from shared sources, not an independent recomputation of every estimator. Neither the
  rendered figure layouts nor any manuscript sentence is certified here; both are T7 and final-assembly checks.
- **Not accepted:** a new inference run, or the completion of E2–E5. No retry is commissioned.

## The 51 findings, by source origin
Every finding names only the field `valid_for_interpretation`. It is **not recorded in this historical schema**: it
is never inferred true, and never taken as evidence that a historical run failed.
- **34 are historical-side absences.**
- **17 are stage-side absences.** Every one of those files is a historical calcification starting file, staged
  unchanged (the run's `report/input_provenance.csv`).
- **None is an E1-produced mass file.** All 17 E1 mass cross-evaluation summaries contain the flag (true, per the
  review).

| Side | File | Origin (from the run's provenance record) | The field |
|---|---|---|---|
| stage side | `results/crosspair/concat_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/concat_cbis_calcs_s2026_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_calcs_s2026_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/trusted_mv_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/trusted_mv_cbis_calcs_s2026_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_calcs_s2026_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/concat_cbis_calcs_s2027_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_calcs_s2027_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/concat_cbis_calcs_s2027_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_calcs_s2027_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/trusted_mv_cbis_calcs_s2027_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_calcs_s2027_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/trusted_mv_cbis_calcs_s2027_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_calcs_s2027_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/concat_cbis_calcs_s2028_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_calcs_s2028_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/concat_cbis_calcs_s2028_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_calcs_s2028_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/trusted_mv_cbis_calcs_s2028_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_calcs_s2028_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/trusted_mv_cbis_calcs_s2028_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_calcs_s2028_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_masses_s2026_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_masses_s2026_random_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_masses_s2026_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_masses_s2026_random_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_masses_s2027_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_masses_s2027_random_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_masses_s2027_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_masses_s2027_random_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_masses_s2028_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/concat_cbis_masses_s2028_random_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_masses_s2028_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/trusted_mv_cbis_masses_s2028_random_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| stage side | `results/crosspair/late_fusion_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/late_fusion_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/late_fusion_cbis_calcs_s2027_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/late_fusion_cbis_calcs_s2027_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/late_fusion_cbis_calcs_s2028_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/late_fusion_cbis_calcs_s2028_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/late_fusion_cbis_masses_s2026_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/late_fusion_cbis_masses_s2027_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/late_fusion_cbis_masses_s2028_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| stage side | `results/crosspair/mnv3_concat_ce_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/mnv3_concat_ce_cbis_calcs_s2026_aligned_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| stage side | `results/crosspair/mnv3_concat_ce_cbis_calcs_s2026_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/mnv3_concat_ce_cbis_calcs_s2026_random_K50/summary.json` | historical input (starting file; equal to PV's inventory and to the historical file) | not recorded in this historical schema |
| historical side | `results/crosspair/mnv3_concat_ce_cbis_masses_s2026_aligned_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |
| historical side | `results/crosspair/mnv3_concat_ce_cbis_masses_s2026_random_K50/summary.json` | E1 output, changed from the historical file | not recorded in this historical schema |

## Limits carried with the accepted outputs (from the review)
- **Pairing policies:** statements about the tested pairing policies only. They are not isolated causal effects of
  the crops or labels, clinical utility, or prevalence in the literature.
- **Environment:** corrected-versus-historical differences include environment differences (control v4; Note S3).
- **Monte Carlo error:** K = 50 Monte Carlo errors still exceed 0.002 in several rows. The separately planned E4
  evidence (K = 500) is distinct.
- **"Every" and "all" claims, and CC/MLO comparisons:** these need their actual per-run intervals and declared row
  sets (`report/per_run_rows.csv`). A mean, sign or range does not substitute.
- **Provenance labels:** historical calcification and Table S6 provenance stay labelled.
- **BUS-BRA:** multi-seed conclusions wait for E2.
- (Left out in this public copy: two lines with internal labels of review comments and the state of the journal revision at that time.)
