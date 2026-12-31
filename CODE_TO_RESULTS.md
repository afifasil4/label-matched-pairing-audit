# Which script belongs to which table and figure

The numbers of tables, figures and notes are those of the revised paper and its Supplementary File 1.

- Paths start at `code/breast_fusion/`. **RA** stands for `code/paper1_revision_analyses/`.
- The commands are in `REPRODUCIBILITY.md`, section 3, and in `CORRECTED_RUNS_COMMANDS.csv`.
- "No" in the last column means: not from the released files, because weights, scores or BUSI-derived files are withheld (`ARTIFACT_AVAILABILITY.md`). New models can be trained from the public datasets, but they are not our models.

## Results of the paper (corrected crops and labels)

| Result | Evaluation | Table or figure made by | Can a reader recompute it? |
|---|---|---|---|
| Table 4, Fig. 3: fixed-model re-pairing test | `scripts/eval_d4_repairing.py` | RA `pc2_tables_r1.py`; RA `make_final_figures.py` | no |
| Table 5: partner-only control with BUSI | `scripts/eval_leakage_control.py` | RA `pc2_saved_scores_r1.py`, `pc2_tables_r1.py` | no |
| Table 6, Fig. 4, Table S1: cross-evaluation | `scripts/eval_crosspair.py` | RA `pc2_tables_r1.py`, `make_final_figures.py` | no |
| Table 7, Table S2: CC/MLO comparison | `eval_ccmlo_singleview.py`, `scripts/verify_ccmlo_ids.py`, `scripts/verify_ccmlo_order.py`, `scripts/eval_ccmlo_context.py` | RA `pc2_tables_r1.py` | the per-run AUROCs, from the data record. The intervals need the bootstrap in `scripts/eval_ccmlo_context.py` |
| Table 8: BUS-BRA replication | `scripts/eval_crosspair.py --us busbra` | RA `pc2_tables_r1.py` | the point estimates, from the data record. The intervals need the bootstrap in `scripts/eval_crosspair.py` |
| Text on the BUS-BRA replication: AUROC of the standalone ultrasound model | `scripts/busbra_us_competence.py` | – | no |
| Table S12, panel A | the results of Tables 6 and 8 | RA `pc2_tables_r1.py`; the paper leaves out one column | no |
| Tables S3, S4 and S31 to S33, Fig. S2: partial matching with 50 replicates; counter-class partners | `scripts/draw_probe_cases.py`, `scripts/check_batch_independence.py`, `scripts/eval_partial_matching.py`, `scripts/eval_crosspair.py` | RA `pc2_tables_r1.py`, `make_final_figures.py` | no |
| Table S5: illustration for late averaging | saved summaries | RA `pc2_tables_r1.py` | no |
| Table S23: three stages of the results | saved tables of the three stages | RA `s23_stages_r1.py` | no |
| Tables S24 to S29: 500 re-pairings, permutation control, bank variations, checks | RA `scores_a.py`, `scores_b.py`, `s6_checks.py`, `s7_first.py`, `s7_second.py`, `s7_results.py` and their helper files | RA `s6_tables_r1.py`, `s6_tables_check_r1.py` | no |
| Table S30: masses without three test images | saved scores and maps | RA `s30_tables_r1.py` | no |
| Table S34: partner-only control with BUS-BRA | `scripts/eval_leakage_control.py --us busbra` | RA `pc2_saved_scores_r1.py`, `pc2_tables_r1.py` | no |
| Fig. S1: learning curves | `scripts/train_cnn_check.py` | RA `make_fig_s1_r1.py` | no |

Figs. 1 and 2 are drawings of the study design and the models. They show no data, and no script of this package makes them.

## Models and pairing rules

| Name in the paper | Name in the commands | Code |
|---|---|---|
| Standalone model (Swin) | `train_unimodal.py` | `src/models/unimodal_model.py` |
| Opinion fusion | `train_fusion_v2.py` | `src/models/fusion_model_v2.py`, `src/models/evidential_fusion.py`, `src/losses/calibration_loss.py` |
| Concatenation; global cross-attention; trusted multi-view | `concat`; `global_xattn`; `trusted_mv` | `src/models/baselines/fusion_baselines.py` |
| Late averaging | `late_fusion` | `src/models/baselines/late_fusion.py` |
| MobileNetV3 concatenation | `mnv3_concat_ce` | `src/models/baselines/cnn_concat.py` |
| Gated spatial cross-attention | `train_fusion.py --pairing ccmlo` | `src/models/fusion_model.py`, `src/losses/evidential_loss.py` |
| Its four ablations | `ablation_…` | `src/models/baselines/ablations.py` |
| Label-matched and label-independent training pairs | rule `aligned`; rule `random` or `--random_us` | `src/data/pseudo_pair_loader.py` |
| Pairs of CC and MLO views | `--pairing ccmlo` | `src/data/ccmlo_loader.py` |

## Data preparation

| Step | Script | Note |
|---|---|---|
| CBIS-DDSM crops and partition | `src/data/preprocess_cbis.py` | its labels are wrong for 43 images |
| Label correction | `scripts/correct_cbis_labels.py` | written for this package, with the study's rule |
| Rebuilt mass crops (Note S2) | `code/paper1_mask_diagnostic/`, then `code/paper1_mass_correction/v2/make_corrected_crops_v2.py` | needs an approval file (`REPRODUCIBILITY.md`, section 6) |
| Audit of the mask sizes (Note S2) | `scripts/audit_cbis_mask_scale.py` | |
| BUSI | `src/data/preprocess_busi.py`, `scripts/audit_busi_duplicates.py`, `scripts/make_busi_review_sheet.py`, `scripts/make_busi_grouped_split.py` | `BUSI_RECONSTRUCTION.md` |
| BUS-BRA | `src/data/preprocess_busbra.py`, `scripts/busbra_gate.py` | |

## Results of the submitted version (original labels)

Supplementary File 1 keeps them as historical records. A reader cannot recompute them, because their scores and pairing maps are not released.

| Result | Script | Note |
|---|---|---|
| Table S6 | `scripts/sensitivity_mass_crops.py` | |
| Tables S7 to S11 | `scripts/make_paper1_tables.py` | |
| Table S12, panel B | not included | |
| Table S13 | training: `train_baselines.py`; evaluation: `scripts/eval_crosspair.py` | the script that assembled the table is not included |
| Tables S14 to S19 | not included | the same methods as Tables S24 to S29 |
| Tables S20 to S22 | not included | exploratory analysis of the excluded results |

Smaller scripts of that version:

- `scripts/summarize_d4.py` and `scripts/summarize_crosspair.py` print one line for each run of the two re-pairing tests.
- `scripts/reconstruct_pairing_maps.py` rebuilt the pairing maps that 24 cross-evaluations had not saved.
- `scripts/rescore_july_env.py` scored the six standalone mammography models again in an earlier software environment (Notes S3 and S4). It needs PyTorch 2.5.1.

### Historical run queue of the BUS-BRA replication

These four files ran and checked the BUS-BRA replication of the submitted version for seed 2026. They are kept because the BUS-BRA protocol and the freeze record refer to them. The corrected analyses did not use them. To run the replication, use the commands in `REPRODUCIBILITY.md`, section 3.

| File in `scripts/` | Purpose |
|---|---|
| `p1r_busbra.ps1` | starts the queue; the setting `P1_PYTHON` names the interpreter |
| `busbra_queue.py` | ran the steps in a fixed order and checked their outputs. It stops without `Paper1/BUSBRA_PROTOCOL.md`. `make_paper1_tables.py` reads its status file |
| `test_busbra_queue.py` | tests of the queue with small substitute commands; needs no data |
| `test_busbra_artifacts.py` | tests of the output checks; needs the study's split files and saved results, so it cannot run from this package |

Comments in these copies were revised. The SHA-256 of `busbra_queue.py` in `protocols/FREEZE_RECORD.md` belongs to the study's file, not to this copy.

## Your own evaluation

`tools/repairing_audit/` applies the fixed-model re-pairing test to the scores of your own model: the scores with the original partners and those under at least two label-independent re-pairings (50 in the paper), with the labels and patient identifiers of the test cases.
