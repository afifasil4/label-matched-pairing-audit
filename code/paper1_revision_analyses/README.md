# Programs of the revision: stored-score analyses, tables and figures

These 23 programs show how we made the analyses with stored scores, the tables and the figures of the revised paper. They are public copies under the MIT License.

**They cannot be run with this package alone:**

- the 15 programs of the stored-score analyses need trained weights, files derived from BUSI, and a plan and run records of the study;
- the eight programs of the tables and figures need result files of the study.

These files are outside the public package (`ARTIFACT_AVAILABILITY.md`). `CHANGES_FROM_RESEARCH_CODE.md` describes the differences between these copies and the study's files.

## Scores and statistics

| Program | What it does |
|---|---|
| `s1_maps.py` | rules for the partner lists: label-matched, 500 label-independent, permuted, partially matched, and reduced banks |
| `s1_stats.py` | AUROC, Monte Carlo error, patient-cluster bootstrap |
| `s1_models.py`, `s1_cache.py`, `s1_common.py`, `s1_contract.py` | loading of the models, format of the stored scores, shared settings and checks |
| `scores_a.py` | computes the stored scores |
| `scores_b.py` | computes scores a second time, with separately written code |
| `scores_judge.py` | rules for comparing two sets of scores |
| `s6_sets.py`, `s6_build.py` | list of the planned results; partner lists and plan of the job |
| `s6_checks.py` | checks that decide which results may be computed |
| `s7_first.py`, `s7_second.py` | the statistics, computed by two separately written programs |
| `s7_results.py` | compares the two programs and writes the results |

Names of BUSI images and duplicate groups are replaced by marks such as `<image 1>`, because files derived from BUSI are not released. With these marks, the functions that form the reduced banks stop, also the one that leaves out one group at a time. `s6_build.py`, `s7_first.py` and `s7_second.py` use them and stop at that point, even with all other files present.

## Tables and figures

| Program | Output |
|---|---|
| `pc2_saved_scores_r1.py` | Monte Carlo error of the partner-only control; comparison of standalone scores |
| `pc2_tables_r1.py` | Tables 4 to 8; Tables S1 to S5; Table S12, panel A; Tables S31 to S34; numbers in the text; data of the figures |
| `make_final_figures.py` | Figs. 3 and 4, and Fig. S2 (called Fig. 5 in the program) |
| `make_fig_s1_r1.py` | Fig. S1 |
| `s6_tables_r1.py`, `s6_tables_check_r1.py` | Tables S24 to S29, and a separate check of their printed cells |
| `s23_stages_r1.py` | Table S23 |
| `s30_tables_r1.py` | Table S30 |

What you should know about these eight programs:

- **Input.** They read the study's own result files in their original form. The public data record holds other files, with running numbers and other names.
- **Checks of the input.** Most of them compare the SHA-256 of each input file with a recorded or given value and stop if it differs. `make_final_figures.py` compares no such value; it checks that the expected runs and numbers of cases are there.
- **Further files.** `s23_stages_r1.py` also needs 49 summary files of the submitted version and `stage1_files_r1.csv`, the list of these files. `s30_tables_r1.py` also needs two internal lists of image names, and it checks the SHA-256 of three helper programs. These values belong to the original files, so it stops when it finds the public copies.
- **What they compute.** Except for `pc2_saved_scores_r1.py` and `s30_tables_r1.py`, which also compute from saved scores, they select, compare, count and round results of other programs, with simple calculations such as differences and the binormal illustration of Table S5. An error in those results would stay in the tables.
- **Printed tables.** The table and figure files in the paper are the files that these programs wrote, with one exception: from Table S12, panel A, we removed the column "BUSI source", because it had the same entry in every row.
- **Not made by these programs:** Tables 1 to 3 and 9 and Figs. 1 and 2, which hold no results of the analyses; the historical Tables S6 to S11, S12 (panel B) and S13 to S22; and some numbers in the running text.

## Names in these programs

- "PC2" in a file name means the second workstation of the study.
- "S1" is the first job of the stored-score analyses, with the original labels; its own scoring programs are not in this package. "S6" is the job with the corrected labels, "S7" its statistics, and "S8" the table step. "S4" is the protocol of the corrected analyses. "D0" is the test of the scoring design. "E3", "E4" and "E5" are the permutation control, the 500 re-pairings and the bank variations (`protocols/README.md`).
- "O3" to "O11" number the results of the stored-score analyses (list at the top of `s6_sets.py`). In the protocols and in `code/breast_fusion/`, "O2" and "O3" mean partial label matching with 50 replicates and the BUS-BRA replication.
- "Draft 43" and "draft 46" are earlier versions of the manuscript.
- Some output files keep the number that a table had when the program was written: `tabS_S32a.tex` and `tabS_S32b.tex` are Table S31, `tabS_S33a.tex` and `tabS_S33b.tex` are Table S32, and `tabS_S34_part1.tex` and `tabS_S34_part2.tex` are Table S33.
- `s1_maps.py` holds the SHA-256 of the study's four split files. Your own files have other values, so the program stops.
- "Letter" in the messages of `s6_tables_r1.py` means the authors' response to the reviewers, which is not in this package.
