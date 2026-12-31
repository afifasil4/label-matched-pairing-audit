# Label leakage in multimodal mammography–ultrasound fusion: code

Code for the article "Label Leakage in Multimodal Mammography–Ultrasound Fusion: A Controlled Audit of Label-Matched Cross-Patient Test Pairing".

Version 0.19, 31 December 2026. Repository: https://github.com/afifasil4/label-matched-pairing-audit. Archived version: https://doi.org/10.5281/zenodo.25825091. Data record: https://doi.org/10.5281/zenodo.25825757.

We tested whether matching mammograms and ultrasound images by diagnosis can reveal the test label. The images came from separately collected datasets. You can run the same pairing check on your own scores with the standalone tool.

This package contains no images, trained weights or per-image scores. For research only; nothing here was tested for clinical use.

## What is here

| Folder | Content |
|---|---|
| `code/breast_fusion/` | data preparation, models, training, re-pairing tests and controls. Run the commands from here |
| `code/breast_fusion/tools/repairing_audit/` | the standalone tool for the re-pairing test; needs only NumPy |
| `code/paper1_mask_diagnostic/`, `code/paper1_mass_correction/v2/` | checks of the crop placement, and the tool that rebuilt 78 mass crops |
| `code/paper1_revision_analyses/` | analyses with 500 re-pairings, permutation control, bank variations, and the programs of the tables and figures |
| `protocols/` | public copies of the frozen protocols of the reported analyses and the records of deviations |
| `run_records/` | public copies of two run records of an earlier analysis |

## What you can do with it

| Task | Possible? | What you need |
|---|---|---|
| Test your own multimodal evaluation | yes | for each test case: the label, a patient identifier, the score with the original partner, and the scores under at least two label-independent re-pairings (50 in the paper). Format: `code/breast_fusion/tools/repairing_audit/README.md` |
| Recompute the point estimates of Table 8 and the per-run AUROCs behind Table 7 | yes | the data record; its README explains how, and gives our test |
| See which 43 CBIS-DDSM labels were corrected | yes | the data record, and the description files and `metadata.csv` of your own download of the dataset (`REPRODUCIBILITY.md`, section 2) |
| Train and evaluate new models with the commands of the study | code and commands are here, but we did not run them from this package | the public datasets and a GPU. New models can give other results (`REPRODUCIBILITY.md`, sections 1 to 3) |
| Recompute the results with BUSI partners | no | the BUSI-derived files, the scores with BUSI partners and the trained weights are withheld (`ARTIFACT_AVAILABILITY.md`) |
| Recompute the results of the submitted version | no | the weights of 60 older models no longer exist; their scores were kept, but they rest on the original labels and are withheld. The per-image scores of the submitted partner-only control were not saved |
| Run the programs in `code/paper1_revision_analyses/` | no | they show the method; their input files are outside this package |

`CODE_TO_RESULTS.md` gives the script and the answer for each table and figure.

## Install

Python 3.11, on Windows, from this folder:

```
py -3.11 -m venv env
env\Scripts\python.exe -m pip install -r requirements.txt
```

For training on a GPU, first install PyTorch 2.9.1 in the build that fits your CUDA version (`REQUIREMENTS.md`). We tested the installation and parts of the code on Windows, without using a GPU, with a local copy of this package (`REPRODUCIBILITY.md`, section 5). The study also ran on Windows; we did not test other systems.

A first check that needs no data, from `code/breast_fusion/`:

```
..\..\env\Scripts\python.exe tools\repairing_audit\tests\test_repairing_audit.py
```

## Before you train

- **Do not use the labels that `src/data/preprocess_cbis.py` writes.** For 43 of the 3,568 images, they are wrong. `scripts/correct_cbis_labels.py` corrects them. We wrote this tool for the package; the program that made the study's own corrected tables is not included. In our test, both gave the same tables.
- **Rebuild the 78 mass crops affected by the mask-size mismatch before training** (`REPRODUCIBILITY.md`, section 2).
- **Our BUSI split is withheld.** `BUSI_RECONSTRUCTION.md` describes how to make your own.
- **`train_fusion.py` is a reduced copy.** No reported model was trained with it.

`REPRODUCIBILITY.md`, section 2, gives the order of these steps.

## Guides

| File | Question |
|---|---|
| `REPRODUCIBILITY.md` | How do I prepare the data, train, evaluate and test? |
| `CORRECTED_RUNS_COMMANDS.csv` | What were the commands, seeds and settings of the corrected analyses? |
| `CODE_TO_RESULTS.md` | Which script made which table or figure? |
| `ARTIFACT_AVAILABILITY.md` | What is released, withheld or lost, and why? |
| `BUSI_RECONSTRUCTION.md` | How do I build the BUSI inputs? |
| `REQUIREMENTS.md`, `RECORDED_ENVIRONMENTS.md` | Which software do I need, and which versions did the study use? |
| `CHANGES_FROM_RESEARCH_CODE.md` | How does this code differ from the study's own files? |
| `PROVENANCE.md` | How was the work conducted? |

## Data

The images stay with their providers. Follow their terms, and do not try to identify or contact participants.

- **CBIS-DDSM:** The Cancer Imaging Archive, CC BY 3.0, https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY
- **BUSI:** from its authors (Al-Dhabyani et al., Data in Brief, 2020)
- **BUS-BRA:** Zenodo record 8231412, CC BY 4.0

No record links a mammogram to an ultrasound examination of the same woman. We did not evaluate clinically paired mammography and ultrasound.

## License and citation

The original code is under the MIT License (`LICENSE`), the documents and protocol copies under CC BY 4.0. Material of others keeps its own terms (`NOTICES.md`).

Please cite this package (`CITATION.cff`) and, once it is published, the article named above.
