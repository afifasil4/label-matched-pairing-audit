# Two run records of an earlier analysis (public copies)

Supplementary File 1 (Note S3, "Run records") describes two exceptions in the records of one analysis. This folder holds public copies of the two records, so that a reader can check that description.

**Which analysis.** The records belong to the analysis made in December 2026 with the corrected mass crops and the *original* labels. Its results are superseded by the analyses with corrected crops and corrected labels, which are the results of the paper. The two records are not records of the final analyses.

| File | What it is | What it reports |
|---|---|---|
| `e1_gate9_adj_1_adjudication.json` | record of a second look, on 7 December 2026, at the start of the training job of 6 December | **The original result was "AMBIGUOUS" and is kept in the record.** The first check could not confirm that the running training process came from the requested start, because the recorded parent links of the processes formed a cycle. After a reviewed correction of the rule, the saved process records were checked again, once. All 32 checks were met, and the link was "ESTABLISHED" under the corrected rule |
| `e1_sa_2_ACCEPTANCE_NOTE.md` | note of 8 December 2026 on the completeness check of the result files | **The status of the check is "SA NOT COMPLETE (51 findings)" and is kept.** All 51 findings concern one field, `valid_for_interpretation`, which the older result format does not record: 34 in the historical files, and 17 in historical calcification files that were used again. No result file of the corrected mass runs was among them |

Neither exception led to a new calculation or changed a reported value.

## What the records do not show
- The corrected rule links the processes by correlation. It is not an authentication, and the process list was not read at one single moment. The cause of the cycle is not known. The record lists these limits under `"limits"`.
- The missing field is not taken to be true. It is also not evidence that an older run failed.
- The records do not show that a result is correct. They do not replace a new run.

## Working names in the files
- "E1" is the analysis named above. "E2" to "E5" are further analyses that were planned with the original labels; "E4" is the one with 500 re-pairings.
- "PV" is the check of the files on the training computer after the run. "SA" (scientific analysis) is the step that assembled the results, tables and figures on the first computer, and "T7" the step that updated the text of the manuscript.
- "Stage side" means the files prepared for the corrected analysis. "Historical side" means the files of the submitted analysis.
- In the first record, "Q", "A" and "B" are the three processes of the start: the start script, the Python launcher and the program that ran the job. The numbers of the processes were given by the operating system for that start only.
- `../PROVENANCE.md` explains the terms "the internal reviewer" and "the assistant".

## Differences from the originals
The originals are kept unchanged by the authors and are not part of this package. Every other line is as in the original.

| File | Lines | Changed lines | SHA-256 of the original | SHA-256 of this copy |
|---|---|---|---|---|
| `e1_gate9_adj_1_adjudication.json` | 627 | 18 lines. Instance number of the start, replaced by `{INSTANCE}`: 106, 118, 121, 131, 153, 156, 435, 543. Random text that marked the start, replaced by `TOKEN`: 188, 550. Folder names, replaced by `RUN_FOLDER`, `ENVIRONMENT_FOLDER` or `PYTHON_FOLDER`: 187, 217, 225, 226, 252, 260, 261. Reference to the internal review, replaced by a role term: 612 | `3F422DE71D2B930B71DE0D0376BF886016996BF52263367D7906853D4641DA4F` | `37CED4D33C7477053573708E2EDCACB465F18BDE05431404919EFD3576B45C1F` |
| `e1_sa_2_ACCEPTANCE_NOTE.md` | 98 in the original, 97 in the copy | 1, 3, 7, 8: names and references to the internal review, replaced by role terms and a short description. 97 and 98: left out (internal labels of review comments and the state of the journal revision at that time); a line says so | `A12B256D7115BACBB2ECBF088C8A9992B2EFF387FD6C6F6D2CC5D62B95E6AC2F` | `26B2EAF30422BF64017D383C2972F1BED58B4E580128914302DCB469060A49D6` |

The hashes written inside the two files refer to internal files of the study, which are not released.

## Records that are not in this package
The first start record with its process list, the logs of the jobs, and the other records of starting, watching and checking the runs are not released, because they hold details of our computers. Note S3 describes the two interruptions of the job with the corrected labels, and `../RECORDED_ENVIRONMENTS.md` lists the recorded software versions.
