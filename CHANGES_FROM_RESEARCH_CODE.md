# Changes from the study's code

The programs in this package are edited copies of the programs that we used in the study. We revised comments, documentation strings and messages for publication, and replaced local paths by settings. The calculations, default values, seeds and output files are those of the study's programs, except where section 2 says otherwise.

**How the copies were compared.** On 31 December 2026, we compared the parsed programs with the study's files, without comments, documentation strings and decorative print lines. Of the 101 Python files that come from the study, 77 are the same program, 9 differ only in messages, help texts, labels of checks or unused names, and 13 differ in other statements, all of which section 2 lists. The other two are the file with the six copied metric functions, each the same as in the study's module, and the reduced training script, in which `train_one_epoch` and `main` differ (section 3). Reworded comments and documentation strings are not listed one by one.

A comparison shows what was changed. It does not show that a program reproduces a result; `REPRODUCIBILITY.md`, section 5, states what was tested.

**Versions.** The corrected analyses recorded the SHA-256 of 50 files of the study's code; the sources of 45 files of this package have the recorded values. For some results of the submitted version, the exact version of the script is not known.

## 1. Kinds of change

All 111 files in `code/`, each counted once.

| Kind | Files | Effect on the calculations |
|---|---:|---|
| Unchanged | 7 | none |
| Comments, documentation or byte-order mark only | 71 | none |
| Messages, help texts, unused imports or an unused variable (section 2) | 11 | none |
| Settings, paths, names or imports (section 2) | 12 | none with the study's settings |
| BUSI names replaced by marks (section 2) | 2 | the functions that form the reduced banks stop |
| Reduced copy (section 3) | 1 | not used for a reported model |
| Written for this package (section 4) | 7 | made no result of the study |
| **Total** | **111** | |

## 2. Changes in the program text

**Settings and paths**

| File | Change |
|---|---|
| `breast_fusion/scripts/p1r_busbra.ps1` | interpreter: `P1_PYTHON` (default: `python`) instead of a fixed path |
| `paper1_mask_diagnostic/diagnostic.py` | pipeline folder: `P1_BREAST_FUSION` (default: `code/breast_fusion` of this package); output folder: `P1_MASK_DIAG_OUT` (default: `results/` beside the script) |
| `paper1_mask_diagnostic/diagnostic_v2.py`, `diagnostic_v3.py` | output folder: `P1_MASK_DIAG_OUT_V2` or `P1_MASK_DIAG_OUT_V3` (default: `results_v2/` or `results_v3/` beside the script) |
| `paper1_mass_correction/v2/make_corrected_crops_v2.py` | project folder: `P1_PROJECT_ROOT`. It has no default: without it, the program stops with "REFUSED". The program expects the list of entries at `paper1_mask_diagnostic/results_v3/entries.csv` in that folder |
| `paper1_mass_correction/v2/test_make_corrected_crops_v2.py`, `paper1_revision_analyses/s1_maps.py` | pipeline folder: `P1_BREAST_FUSION` (default: `code/breast_fusion` of this package) |
| `paper1_revision_analyses/s23_stages_r1.py`, `s30_tables_r1.py` | folder of the result files: `P1_RUNS` (default: `runs` in the current folder) instead of a fixed path |

**Names and imports**

| File | Change |
|---|---|
| `breast_fusion/src/losses/calibration_loss.py` | the loss function is now called `opinion_fusion_loss` |
| `breast_fusion/src/evaluation/fusion_v2_metrics.py` | holds six functions (`aurc`, `bootstrap_auroc_ci`, `brier_score`, `ece_full`, `net_benefit`, `risk_coverage_curve`), copied from a larger module that is not released |
| `breast_fusion/train_fusion_v2.py` | imports five of these functions and calls the renamed loss |
| `breast_fusion/tests/test_prediction_io.py`, `test_resume.py`, `test_resume_unit.py` | moved here from `scripts/` |
| `paper1_revision_analyses/s1_contract.py` | a mark replaces the name of another project in one check. The check now looks for this mark, so the public copy no longer finds files of that project |
| `paper1_revision_analyses/make_final_figures.py` | the file had another name in the study |

**BUSI names.** In `paper1_revision_analyses/s1_maps.py` and `s7_second.py`, names of images and duplicate groups became marks such as `<image 1>`. With these marks, the functions that form the reduced banks stop. `s6_build.py` and `s7_first.py` call those of `s1_maps.py` and stop at the same point.

**Messages and unused code**

- **Unused imports removed:** `train_baselines.py`, `train_fusion.py`, `train_fusion_v2.py`, `train_unimodal.py`, and in `src/`: `analysis/visualize_training.py`, `data/preprocess_busi.py`, `data/preprocess_cbis.py`, `evaluation/metrics.py`, `losses/calibration_loss.py`, `models/baselines/late_fusion.py`. In `train_unimodal.py`, one unused variable was also removed.
- **Help texts and messages reworded:** the four training scripts; `src/data/preprocess_cbis.py` (the help of `--metadata_csv` now says that the columns of this file are printed and that it gives no labels); `make_final_figures.py` (figure numbers in the help text); one sentence on the page that `scripts/make_busi_review_sheet.py` writes; four labels of checks and one message in `test_repairing_audit.py` and `test_make_corrected_crops_v2.py`.
- **Decorative lines on the screen removed:** the four training scripts and the two preprocessing scripts named above.
- **`scripts/00_preprocess_all.bat`:** shorter titles, and without its last step, which only counted the image files.
- **Changed with the documentation string:** `make_fig_s1_r1.py`, `pc2_saved_scores_r1.py` and `pc2_tables_r1.py` print this string when they are called with wrong arguments.

## 3. `train_fusion.py`: a reduced copy

The study's script also holds code for options and a model that are not part of this study. The six reported models of this type used none of them. The copy leaves this code out. No reported model was trained with the copy.

- **Removed:** the import, options and branch of a model that is not part of this study; an extra gate loss, whose default weight was 0; the start from single-modality weights; the option for whole-breast images.
- **Changed as a result:** the parameter list of `train_one_epoch` and its call in `main`, the experiment name, the indentation of one block, and three printed messages. The script also saves its options, so the saved list is shorter than in the study's runs.
- **Reworded:** the documentation string, help texts and messages, among them those about the CC/MLO pairs. One unused import was removed.

## 4. Files written for this package

| File | Purpose |
|---|---|
| `breast_fusion/scripts/correct_cbis_labels.py` | makes the corrected label tables from the dataset's description files |
| `breast_fusion/tests/test_correct_cbis_labels.py` | tests of that script |
| `breast_fusion/tests/test_fusion_v2_metrics.py` | tests of the copied metric functions |
| `breast_fusion/tests/check_training_import.py` | checks that three training scripts can be imported, and that opinion fusion uses the copied metric functions |
| `breast_fusion/tests/__init__.py` | empty file |
| `paper1_mass_correction/v2/check_crop_paths.py` | checks that the crop tool reads its project folder from the setting, and stops without it |
| `paper1_revision_analyses/README.md` | guide to the programs of that folder |

## 5. Points to know when you read the code

| File | Point |
|---|---|
| `breast_fusion/src/data/preprocess_cbis.py` | The function that assigns the labels uses the patient number and the breast side, and takes the first matching row. It compares neither the view nor the abnormality number. This is the error in the original labels, which `correct_cbis_labels.py` corrects. We kept the function because it made the original label tables |
| `breast_fusion/src/data/preprocess_cbis.py`, `paper1_mass_correction/v2/make_corrected_crops_v2.py` | If the 1st and the 99th percentile of a crop are equal, `percentile_window` does not scale the crop, and the 8-bit image is not valid. The scripts give no message |
| `breast_fusion/scripts/check_batch_independence.py`, `breast_fusion/scripts/rescore_july_env.py` | The JSON files that they write can hold paths of your computer. Remove these paths before you share the files |
| `breast_fusion/src/evaluation/metrics.py` | `auroc_with_ci` uses a standard-error formula of the Hanley and McNeil type. The intervals in the paper come from a bootstrap over patients, or over Cases for the BUS-BRA ultrasound model |
| `breast_fusion/scripts/train_cnn_check.py` | The seed is set directly before the model is built, so both training rules are expected to start from the same weights in the same environment. The script does not save or compare these weights |
| `breast_fusion/eval_ccmlo_singleview.py` | The paper does not compare the methods with the better single view, because that view would be chosen on the test set. It compares each method with late averaging and reports both views separately |

`ARTIFACT_AVAILABILITY.md` lists the programs that are not included.
