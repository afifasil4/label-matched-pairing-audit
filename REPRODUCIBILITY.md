# Running the analyses

This guide gives the order of the steps and the commands of the corrected analyses of the paper. The commands come from the study's run list and from the headers of the scripts.

**We processed no study images with this package, and we trained or evaluated no study model with it.** Section 5 says what was tested. A new training gives a new model, and its results can differ from those in the paper. `ARTIFACT_AVAILABILITY.md` lists the files that are missing here, with the reasons.

## 0. Environment

`REQUIREMENTS.md` explains the installation. `RECORDED_ENVIRONMENTS.md` lists the versions that the study recorded.

- **Paths.** A path that begins with `code/` or `protocols/` starts at the main folder of the package. Every other path starts at `code/breast_fusion/`.
- **Working folder.** Run the commands from `code/breast_fusion/`, unless a step names another folder.
- **Interpreter.** `python` means the Python of the new environment. Activate it first, from the main folder of the package (`env\Scripts\activate.bat`, or `env\Scripts\Activate.ps1` in PowerShell), or write its full path.

A few scripts read a setting from an environment variable:

| Variable | Meaning | Default |
|---|---|---|
| `P1_BREAST_FUSION` | folder of the pipeline, for the crop diagnostics, the test of the crop tool and `s1_maps.py` | `code/breast_fusion/` |
| `P1_MASK_DIAG_OUT`, `_V2`, `_V3` | output folders of the three crop diagnostics. Keep the defaults for section 2: the second diagnostic reads `results/`, and the crop tool reads `results_v3/` | `results/`, `results_v2/`, `results_v3/` beside the scripts |
| `P1_PROJECT_ROOT` | root folder of the crop tool | none: the tool stops (section 6) |
| `P1_RUNS` | folder of result files, for two table programs that need withheld files | `runs` in the current folder |

## 1. Get the data

| Dataset | Source | Place it in |
|---|---|---|
| CBIS-DDSM, images | The Cancer Imaging Archive, https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY (CC BY 3.0) | `data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM/`. The crop diagnostics and the crop tool expect this folder name |
| CBIS-DDSM, four case description files | the same page | `data/raw/CBIS-DDSM-csv/` |
| BUSI | its authors (Al-Dhabyani et al., Data in Brief, 2020). We could not establish the terms of use of the data | `data/raw/BUSI/Dataset_BUSI_with_GT/` |
| BUS-BRA | Zenodo record 8231412 (CC BY 4.0) | `data/raw/BUS-BRA/extracted/BUSBRA/` |

Follow the usage policy of The Cancer Imaging Archive.

## 2. Prepare the data

Keep this order. The crop tool compares folder names with the first labels, so the labels are corrected after the crops.

**Step 1. CBIS-DDSM crops, tables and partition**

`python src/data/preprocess_cbis.py --dicom_dir data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM --csv_dir data/raw/CBIS-DDSM-csv --out_dir data/processed --splits_dir data/splits --target_size 384 --seed 2026`

`scripts/00_preprocess_all.bat` runs this command and the first BUSI command together. The step also divides the images into training, validation and test sets. The study kept this partition, so do not make it again after the labels are corrected.

**Step 2. Ultrasound images**

- BUSI: follow `BUSI_RECONSTRUCTION.md`. Our split file, duplicate groups and review file are withheld.
- BUS-BRA: `python -I src/data/preprocess_busbra.py data/raw/BUS-BRA/extracted/BUSBRA`. Optional checks of the dataset: `python -I scripts/busbra_gate.py data/raw/BUS-BRA/extracted/BUSBRA results/busbra_gate`.

**Step 3. Rebuild 78 mass crops**

For 78 mass images, the mask has other dimensions than the mammogram, and the first crop can be misplaced. We do not publish a list of them.

1. From `code/paper1_mask_diagnostic/`, in this order: `python -I -B diagnostic.py --run`, `python -I -B diagnostic_v2.py --run`, `python -I -B diagnostic_v3.py --run`. They find the images from your own tables. The third writes `results_v3/entries.csv`, which the crop tool reads.
2. From `code/paper1_mass_correction/v2/`, with `P1_PROJECT_ROOT` set (section 6), three commands one after the other:
   - `python -I -B make_corrected_crops_v2.py --preflight --k 1.0758 --report preflight.json` checks the inputs and writes a report, but no crop.
   - `python -I -B make_corrected_crops_v2.py --template --k 1.0758 --report preflight.json --out <new folder> --protocol <text file with your plan>` prints an approval file. Save it as `approval.json` in UTF-8 without a byte-order mark, read the report, and fill in `approved`, `approved_by` and `approved_at`. The new folder must not exist yet and must lie outside `code/breast_fusion/`; otherwise the next command stops.
   - `python -I -B make_corrected_crops_v2.py --build --approval approval.json` writes the new folder.
3. The new folder holds all 1,696 mass crops, 78 of them rebuilt, with new normalization values. Keep the first crops in another place, then copy `data/processed/cbis_masses/` of the new folder to the same path in `code/breast_fusion/`.

**Step 4. Correct the labels**

`src/data/preprocess_cbis.py` gives an image the pathology of the first record that it finds for the same patient and breast side. For 43 of the 3,568 images (32 calcification and 11 mass images), this gives the wrong binary label. The script is kept as part of the record of the original processing.

`python scripts/correct_cbis_labels.py --csv_dir data/raw/CBIS-DDSM-csv --splits_dir data/splits --out_dir data/splits_corrected`

The tool gives each image the label of its own record and prints how many labels it changed. It was written for this package; the study used another program with the same rule. From the study's first tables, the tool made the same two corrected tables as that program. Keep the first tables in another folder, then copy the two new tables into `data/splits/`.

**Step 5. Optional: use the study's partition**

Your partition can differ from ours. To train and test on ours:

1. Run `number_images.py join` of the data record once for each of your two CBIS-DDSM tables, each time with a new output folder. It leaves your table unchanged and writes two tables with the same file name: `joined/` holds your columns and our numbers; `loader/` holds the table for the data loaders, with our partition and the corrected labels.
2. Keep your first tables in another folder. Then copy the two tables of `loader/` into `data/splits/`, with the names `cbis_calcs_splits.csv` and `cbis_masses_splits.csv`. The loaders read only these two names.
3. Replace the values in `norm_stats.txt` by those of `normalization.csv` in the data record, or compute them again on the new training images.

The README of the data record explains the script and the limits of our test.

**Keep the tables on your own computer.** They hold patient numbers and image names of the dataset. This also holds for the lists that the steps above write.

### Which labels were corrected

The script of the data record compares the first label of every image with the label of its own record. It opens no image. From `code/breast_fusion/`:

`python <data record>/number_images.py labels --csv_dir data/raw/CBIS-DDSM-csv --archive_list <metadata.csv> --package . --record <data record> --out_dir <new folder>`

- `metadata.csv` is the list of folder names that the download tool of the archive writes beside the images.
- The script stops if one of the four description files differs from ours, because the first rule depends on the order of the rows.
- `label_comparison.csv` has one row for each of the 3,568 images. In our test, it showed the same 43 changed labels as our records. For 11 more calcification images, only the benign code differs; their binary label did not change.
- This mode loads three functions of `src/data/preprocess_cbis.py`, so it needs numpy, pandas, Pillow, pydicom and scikit-learn.

### What is known about the study's own crops

The records do not say which version of the preprocessing script made the study's first crops. In a test on 4 November 2026, the crop function gave the same pixels as the stored first crops for all 110 images that we compared, among them the 78 of step 3; the other crops were not compared, and the version of the script in that test was not recorded.

## 3. Train and evaluate: the corrected analyses

Seeds: 2026, 2027 and 2028. `<task>` is `cbis_calcs` or `cbis_masses`.

`CORRECTED_RUNS_COMMANDS.csv` lists 198 steps with their full commands: 108 trainings, 12 late averages, which train nothing, and 78 other evaluations and checks.

| Steps in the table | Script in this package? | What they need |
|---|---|---|
| 102 trainings | yes | images and tables; 42 of them also need a BUSI split |
| 6 trainings with `train_fusion.py` | a reduced copy (step 4) | images and tables |
| 85 late averages, evaluations and checks | yes | trained models or results of earlier steps, and in most cases the images; with BUSI partners, also a BUSI split |
| 5 checks and controls | no; a note in the row says so | for three of them, use the BUS-BRA command in step 6. The other two compared case identifiers |

### Step 1. Standalone models

`python -u train_unimodal.py --dataset <dataset> --data_root data --epochs 45 --freeze_epochs 5 --warmup_epochs 3 --patience 12 --batch_size 16 --lr_backbone 2e-05 --lr_head 0.001 --weight_decay 0.01 --num_workers 0 --seed <seed> --save_dir <folder>`

| Dataset | Folder | Models |
|---|---|---:|
| `cbis_calcs`, `cbis_masses` | `checkpoints/unimodal_s<seed>` | 6 |
| `busi_grouped` | `checkpoints/p1r_unimodal_s<seed>` | 3 |
| `busbra` | `checkpoints/p1r_busbra_unimodal_s<seed>` | 3 |

The five epochs with a frozen encoder come before the 45. The correction of the mammography labels does not affect the six ultrasound models, so the corrected analyses used the earlier ones. They are not in the table of commands.

The test AUROC of the BUS-BRA model, with its interval, comes from `python scripts/busbra_us_competence.py --seed <seed>`. The script always writes `results/busbra_us_competence.json` and does not overwrite it, so rename the file before the next seed.

### Step 2. Mammography with ultrasound partners

| Models | Command | Number |
|---|---|---:|
| Opinion fusion | `python -u train_fusion_v2.py --mammo_dataset <task> --us_dataset busi_grouped --pairing pseudo --data_root data --epochs 40 --warmup_epochs 3 --patience 12 --batch_size 8 --lr_backbone 5e-05 --lr_head 0.0002 --weight_decay 0.0001 --t_anneal 10 --modality_dropout_p 0.3 --conflict_k0 0.5 --conflict_temp 0.1 --corrupt_p 0.0 --degrade_us 0 --delta 0.1 --num_workers 0 --seed <seed> --save_dir checkpoints/p1r_fusion_v2_s<seed>` | 6 |
| Concatenation and trusted multi-view, BUSI | `python -u train_baselines.py --model <concat or trusted_mv> --mammo_dataset <task> --us_dataset busi_grouped --pairing pseudo --data_root data --epochs 40 --patience 12 --batch_size 8 --lr_backbone 5e-05 --lr_head 0.0002 --weight_decay 0.0001 --num_workers 0 --seed <seed> --unimodal_dir checkpoints/unimodal --save_dir checkpoints/p1r_aligned_s<seed>` | 12 |
| The same with label-independent training partners | add `--random_us`; folder `checkpoints/p1r_random_s<seed>` | 12 |
| Concatenation, BUS-BRA | the same two commands with `--model concat --us_dataset busbra`; folders `checkpoints/p1r_busbra_aligned_s<seed>` and `checkpoints/p1r_busbra_random_s<seed>` | 12 |
| MobileNetV3 | `python -u scripts/train_cnn_check.py --mammo <task> --us busi_grouped --rule <aligned or random> --epochs 40 --patience 12 --batch_size 8 --lr_backbone 5e-05 --lr_head 0.0002 --weight_decay 0.0001 --max_batches 0 --seed <seed>` | 12 |

### Step 3. Late averaging (no training)

`python -u train_baselines.py --model late_fusion --mammo_dataset <task> --us_dataset <busi_grouped or busbra> --pairing pseudo --data_root data --epochs 40 --patience 12 --batch_size 8 --lr_backbone 5e-05 --lr_head 0.0002 --weight_decay 0.0001 --num_workers 0 --seed <seed> --unimodal_dir checkpoints/unimodal_s<seed> --us_unimodal_dir <folder of the ultrasound model> --save_dir <folder>`

It averages the scores of two standalone models. The folder of the ultrasound model is `checkpoints/p1r_unimodal_s<seed>` for BUSI and `checkpoints/p1r_busbra_unimodal_s<seed>` for BUS-BRA. The output folder is `checkpoints/p1r_aligned_s<seed>` or `checkpoints/p1r_busbra_aligned_s<seed>`. The training options have no effect here. If one of the two models is missing, the script prints `ERROR` but ends without an error code, so check that `test_results.json` was written.

### Step 4. Paired CC and MLO views

`python -u train_baselines.py --model <model> --mammo_dataset <task> --us_dataset busi --pairing ccmlo --data_root data --epochs 40 --patience 12 --batch_size 4 --lr_backbone 5e-05 --lr_head 0.0002 --weight_decay 0.0001 --num_workers 0 --seed <seed> --unimodal_dir checkpoints/unimodal --save_dir <folder>`

- `concat`, `global_xattn`, `trusted_mv`: folder `checkpoints/baselines_ccmlo_s<seed>` (18 models).
- `ablation_learned_gate`, `ablation_non_evidential`, `ablation_unidir`, `ablation_reduced`: folder `checkpoints/ablation_ccmlo_s<seed>` (24 models).
- With `--pairing ccmlo`, the script loads mammograms only. `--us_dataset busi` is the default of an option that has no effect here.
- The loader leaves out a lesion if its two views have different labels: two training and one test lesion among the masses, none among the calcifications.
- The gated spatial cross-attention model (6 models): `train_fusion.py` with `--pairing ccmlo`; the six commands are in `CORRECTED_RUNS_COMMANDS.csv`. The script in this package is a reduced copy, and no reported model was trained with it. `CHANGES_FROM_RESEARCH_CODE.md` lists what was removed. The loss of this model uses no class weights.

### Step 5. Re-pairing tests with 50 re-pairings

- Fixed-model test: `python -u scripts/eval_d4_repairing.py --mammo <task> --seed <seed> --K 50`. The default is 20, so give the number. The script compares its label-matched AUROC with the value that the training saved, but it does not stop if they differ. Check that `A_L_reproduces_training_report` is `true` in `results/d4/<task>_s<seed>_K50/summary.json`; it was true in all six reported runs. The script overwrites an earlier result in this folder.
- Cross-evaluation: `python -u scripts/eval_crosspair.py --model <late_fusion, concat, trusted_mv or mnv3_concat_ce> --mammo <task> --seed <seed> --rule <aligned or random> --K 50`. For BUS-BRA, add `--us busbra` (`late_fusion` and `concat` only). Late averaging has only the rule `aligned`.

### Step 6. Partner-only control (after step 5)

- BUSI, all seeds at once: `python -u scripts/eval_leakage_control.py`
- BUS-BRA, one seed at a time: `python -u scripts/eval_leakage_control.py --us busbra --seed <seed>`. The script always writes `results/leakage_control_busbra/summary.json` and does not overwrite it. Rename the file to `summary_s<seed>.json` before the next seed.

### Step 7. Partial label matching (after steps 1 to 3 and 5)

1. Copy `protocols/PARTIAL_MATCHING_PROTOCOL.md` into the folder `Paper1/`.
2. Draw the probe cases, in one line: `python -c "import sys; sys.path[:0] = ['.', 'scripts']; from pathlib import Path; from src.data.datasets import build_dataset; from draw_probe_cases import probe_list; p = Path('Paper1/generated/o2_probe_cases.json'); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(probe_list(build_dataset, 'data'))"` In our test with the study's tables, this command drew the study's cases. The file also names the version of NumPy.
3. `python -u scripts/check_batch_independence.py`. If a model class fails this check, the next script stops.
4. `python -u scripts/eval_partial_matching.py` (48 evaluations with BUSI partners).

### Step 8. CC/MLO evaluation (after steps 1 and 4)

1. `python -u eval_ccmlo_singleview.py --seeds 2026 2027 2028 --datasets cbis_calcs cbis_masses`
2. `python -u scripts/verify_ccmlo_ids.py`
3. `python -u scripts/verify_ccmlo_order.py`
4. `python -u scripts/eval_ccmlo_context.py`

### What the study ran in addition

In 126 further steps, a separate program read the test images again, recorded their identifiers and compared the scores with the saved ones. It is not needed to train or evaluate a model and is not included, so the step numbers in the table of commands have gaps.

## 4. Tables and figures

- **Of the paper:** `code/paper1_revision_analyses/`. These programs show how we made the analyses with stored scores, the tables and the figures. Running them requires files that are outside this package; the `README.md` of that folder names them.
- **Historical tables of the submitted version:** `scripts/make_paper1_tables.py`, from saved summaries, which are withheld.

`CODE_TO_RESULTS.md` gives the script for each table and figure.

## 5. Tests

We tested a local copy of this package once, on 31 December 2026, before its publication (Windows, GPU hidden). The tests in the table ran in a new environment made from `requirements.txt`: Python 3.11.9, PyTorch 2.9.1, NumPy 2.4.6. After the test, only documents, the license file and `CITATION.cff` were changed, and no program.

**Tests of the package**

| Test | Command | Needs | Our result |
|---|---|---|---|
| Re-pairing tool | `python tools/repairing_audit/tests/test_repairing_audit.py` | NumPy only. The reproduction tests in it need result files of the study and are skipped without them. Run it before section 3, step 5: if `results/crosspair/concat_cbis_calcs_s2026_aligned_K50/` holds a run of your own, they compare the tool with that run | 31 checks passed; the reproduction tests were skipped |
| Metric functions | `python -m unittest tests.test_fusion_v2_metrics` | no data | 8 tests passed |
| Label correction | `python -m unittest tests.test_correct_cbis_labels` | no data | 5 tests passed |
| Imports of `train_unimodal.py`, `train_baselines.py` and `train_fusion_v2.py` | `python -m tests.check_training_import` | no data | passed (4 modules, 5 names) |
| Crop tool, from `code/paper1_mass_correction/v2/` | `python check_crop_paths.py`; `python test_make_corrected_crops_v2.py` | no data | 2 cases and 101 tests passed |
| Saved predictions | `python tests/test_prediction_io.py` | no data | 12 checks passed |
| Interrupted trainings | `python tests/test_resume_unit.py` | no data; uses a toy model | 13 checks passed |
| Interrupted trainings, on a GPU | `python tests/test_resume.py report` | GPU; prepared images and tables of `cbis_calcs` and `busi_grouped` | not run |
| Historical BUS-BRA run queue (`CODE_TO_RESULTS.md`) | `python scripts/test_busbra_queue.py` | no data | 26 checks passed |
| Its output checks | `python scripts/test_busbra_artifacts.py` | result files of the study | not run |

**Further checks.** All 107 Python files compile, the 27 modules of `src/` can be imported, and 16 programs show their help. In the tested guides and in `CORRECTED_RUNS_COMMANDS.csv`, 233 commands name a script and options that exist; this check compared names and did not run the commands. With the study's own tables, not tables that a reader made with section 2, the label tool made the study's two corrected tables, byte for byte; the loaders formed the 137 calcification and 154 mass test pairs of CC and MLO views; the command of section 3, step 7, selected the study's probe cases in both environments; and the six commands of `train_fusion.py` selected the paired views, but we stopped them before a model was made. The compile check, the check of the command names and the comparison with the study's programs (`CHANGES_FROM_RESEARCH_CODE.md`) ran only with the study's Python (also version 3.11.9).

**Not tested:** processing of study images, the study's training and evaluation pipelines, the tables and figures of the paper, a GPU, another operating system or Python version, and a download from the public archive. The programs in `code/paper1_revision_analyses/` were compared with the study's files and compiled, but not started. No model of the study was loaded, and no performance value of the paper was computed again. `requirements.txt` fixes only the version of PyTorch, so a later installation can bring other versions of the other packages.

These tests do not show that the pipeline reproduces a reported result.

## 6. Reference

### Folder `Paper1/`

In the study, this folder held the protocols and some small files. A few scripts read from it or write to it. Create it as `code/breast_fusion/Paper1/` before you run them.

| Script | Reads or writes | Where to get it |
|---|---|---|
| `scripts/audit_cbis_mask_scale.py` | writes two lists to `Paper1/generated/` | – |
| `scripts/check_batch_independence.py` | reads `Paper1/PARTIAL_MATCHING_PROTOCOL.md` | copy it from `protocols/` |
| the same | reads `Paper1/generated/o2_probe_cases.json` | section 3, step 7 |
| `scripts/sensitivity_mass_crops.py`, `scripts/make_paper1_tables.py` | read the lists of the mask audit | first row |

The public copies of the protocols have other SHA-256 values than the originals (`protocols/CHANGE_RECORD.md`). A hash that these scripts write therefore differs from the study's.

### Crop tool layout

`code/paper1_mass_correction/v2/make_corrected_crops_v2.py` stops until `P1_PROJECT_ROOT` is set. It expects under that folder:

- `breast_fusion/data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM/`: the images of section 1;
- `breast_fusion/data/splits/cbis_masses_splits.csv` and `breast_fusion/data/processed/cbis_masses/`: from section 2, step 1;
- `paper1_mask_diagnostic/results_v3/entries.csv`: from section 2, step 3.

If you keep the folders of this package, set `P1_PROJECT_ROOT` to the full path of its folder `code`.

**Approval file.** The build step stops if the program or one of its inputs has another SHA-256 than in the approval file, so make this file yourself for your own inputs. The approvals of the study do not fit this copy. Do not switch off this check.
