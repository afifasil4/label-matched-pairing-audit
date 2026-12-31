# What is released, withheld or lost

- **Package:** in this package.
- **Data record:** in the separate record at https://doi.org/10.5281/zenodo.25825757.
- **Withheld:** exists, but is not released, for the reason given.
- **Lost:** no longer exists.

"Corrected analyses" are the analyses of the paper, with corrected crops and labels. "Submitted analyses" are those of the first submitted version.

## Code and documents

| Artifact | Status | Detail |
|---|---|---|
| Data preparation, training, evaluation, crop diagnostics and crop tool | **Package** | 81 files. `CHANGES_FROM_RESEARCH_CODE.md` describes the differences from the study's files |
| Stand-alone re-pairing tool with its tests | **Package** | needs only your own scores and pairings |
| Training script of the gated spatial cross-attention model | **Package**, as a reduced copy; the study's script is **withheld** | the study's script also contains code that is not part of this study. No reported model was trained with the reduced copy |
| 15 programs of the stored-score analyses and eight programs of the tables and figures | **Package** | they show how we made these results. Their input files are outside this package (`code/paper1_revision_analyses/README.md`) |
| Commands and settings | **Package** | `CORRECTED_RUNS_COMMANDS.csv`. The study used no separate configuration files |
| Protocols, record of deviations, freeze records | **Package**, as public copies | `protocols/CHANGE_RECORD.md` lists every changed line. One protocol, for a table that the paper does not report, is not released |
| Visual check of the rebuilt mass crops | **Package**, as a summary; the record and the per-entry checklist are **withheld** | the record holds names and internal correspondence; the checklist holds image names and the same two answers in every row |
| Two run records of an analysis with corrected crops and original labels | **Package**, as public copies | they document the two exceptions that Note S3 describes |
| Other run records, and the programs that started, watched and checked the runs | **Withheld** | they hold details of our computers. `RECORDED_ENVIRONMENTS.md` gives the recorded software versions |
| Table that linked the numbers of the submitted version to files | **Withheld** | its numbers are replaced |
| Exact code versions of the earliest runs | **Lost** | |

## Data without BUSI

| Artifact | Status | Detail |
|---|---|---|
| Split files and normalization statistics of the CBIS-DDSM crops and of BUS-BRA | **Data record** | with corrected labels and running numbers |
| Pairing maps, per-image scores and summaries of the BUS-BRA replication, corrected analyses | **Data record** | 18 runs. With these scores, we reproduced the point estimates of Table 8 exactly, but did not recompute the intervals |
| Per-lesion scores and summaries of the CC/MLO comparison, corrected analyses | **Data record** | 48 jointly trained runs, the single views and late averaging. With these scores, we reproduced the 42 per-run AUROCs behind Table 7 exactly, but did not recompute the intervals |
| Lists of the images with rebuilt crops (78), corrected labels (43) or discrepant crops (seven) | **Not released as separate lists** | to publish no more dataset identifiers than needed. Supplementary File 1, Note S9, gives the rules that define them. A script of the data record finds the 43; we tested it. The rules for the 78 and the seven were not tested with the files that a reader gets |
| Pairing maps and scores of the submitted analyses | **Withheld** | they rest on the original labels, and the corrected results replace them |
| Maps and stored scores of the stored-score analyses with BUS-BRA partners; scores of the standalone BUS-BRA ultrasound models | **Withheld** | not prepared and checked for release |
| Images, image crops and overlays | **Not redistributed** | get the images from their providers |

## Files derived from BUSI

All of them are **withheld**, because we could not establish the terms of use of the BUSI data: split files, duplicate groups, exclusion list and review file; normalization statistics; pairing maps, per-image scores, partial-matching curves and summaries of the analyses with BUSI partners. `BUSI_RECONSTRUCTION.md` describes how to build a split from your own copy; it will probably not equal ours.

## Trained weights

| Weights | Status | Detail |
|---|---|---|
| 108 models of the corrected analyses | **Withheld** | 42 of them were trained with BUSI images |
| Kept models of the earlier analyses | **Withheld** | among them 35 checkpoint files of the analyses with three seeds. We give no total, because our records differ on the number of the oldest ones |
| 60 models of the submitted analyses | **Lost** | 12 Swin cross-evaluation models and the 48 jointly trained CC/MLO models. Their scores were kept |

We have not established whether the terms of the ImageNet-pretrained starting weights and, for the models trained with BUSI, of the BUSI data allow us to redistribute trained weights.

## Two gaps in the records of the submitted analyses

- **Rebuilt pairing maps.** 24 cross-evaluations did not save their pairing maps. The maps were rebuilt later from code and seeds. In the corrected analyses, the maps were saved during the runs or before the scoring.
- **Partner-only control.** The per-image scores were not kept; only the summaries were saved.

## Programs that are not included

- Programs that prepared, started, watched and checked the runs, including the 126 identity checks.
- The program that made the study's corrected label tables.
- Programs that compared the mass crops with the lesion crops supplied by the dataset.
- Programs that made the rows for the seeds 2027 and 2028 of the earlier three-seed tables, the script of Table S13, and one table patch.
- The program that tested the scoring design, and those of the exploratory analysis of the excluded results.
- A starter script of the partner-only control with BUS-BRA, and a script that compared case identifiers of the CC/MLO comparison. Both are marked in `CORRECTED_RUNS_COMMANDS.csv`.
- The internal programs that made and tested the data record, and that made `CORRECTED_RUNS_COMMANDS.csv`.
- Older scripts that no reported analysis uses: drivers of the study's own computers, two scripts for optional datasets, one loader, one inventory script, a setup check, the figures of the submitted version, and a script that printed details of the first crop diagnostic before its amendment.
