# Freeze record of the protocol for the corrected analyses (r1, 25 Dec 2026)

> **Status.** Both decisions are given: the technical review has accepted the protocol, and the first author has adopted it. The technical check of this record is still open. Until it is done, the SHA-256 in field 3 is not entered into the program that prepares the trainings (condition 7).

| # | Field | Value |
|---|---|---|
| 1 | File | `S4_CORRECTED_ANALYSIS_PROTOCOL_DRAFT_r8_2026-12-25.md` |
| 2 | Size | 56,426 bytes |
| 3 | SHA-256 | 15A74C118ECA6970A231F6DBC6871BC7CCB8D56F782CED51AFEE2601F4447F07 |
| 4 | Static check of the text: nothing lost against r7 outside the listed places; hashes, counts and open fields | done on 25 December 2026 |
| 5 | **First decision, technical review** | accepted with conditions on 25 December 2026, 19:54:55 (East Africa Time), for exactly the file with the SHA-256 in field 3 |
| 6 | Check of the texts that depend on the protocol (Table S14, Limitations, response to Reviewer 1, Concern 5, cover letter) | done; the four text files were accepted on 25 December 2026, 20:37:39 (East Africa Time), as working text for new versions, subject to the placeholder, location and final-PDF checks |
| 7 | **Second decision, adoption by the first author** | exact words: "I have read the summary. I adopt the protocol for the corrected analysis, draft r8 (SHA-256 15A74C118ECA6970A231F6DBC6871BC7CCB8D56F782CED51AFEE2601F4447F07), including the exception in section 7.5." |
| | | date and time: 25 December 2026, 20:39:11 East Africa Time (17:39:11 UTC) |
| | | typed by the first author in the working session of the operator of the training computer. The words and the time were compared with the log of that session when this record was written |
| 8 | SHA-256 of the file in field 1, calculated again after field 7 | 15A74C118ECA6970A231F6DBC6871BC7CCB8D56F782CED51AFEE2601F4447F07, calculated by the operator on 25 December 2026, 20:39:24 (East Africa Time). It equals field 3, so the file is unchanged |
| 9 | Date and time of the freeze | 25 December 2026, after 20:39:24 (East Africa Time). The exact time is the time at which this file was written. It is read from the file system at the technical check and is recorded there together with the SHA-256 of this record |

**What the author was asked.** The question named the exact SHA-256, the exception in section 7.5 and the author's summary of the protocol (r3, 25 December 2026). It also said that automatic recovery after a power cut is not set up and not verified on the training computer. The author's words equal the line that was offered.

## Conditions of the technical review

1. The result of the crop check keeps its scope: 1,696 mass crops compared, 1,689 agree, 7 differ; 78 rebuilt crops; the numbers for each partition; and the unexplained server error (HTTP 500). It shows neither that a crop or a diagnosis is correct nor an effect on training.
2. **The patient and lesion numbers of protocol sections 2.8 and 4.6 are reported by the record of the check.** The internal tables with patients and lesions were not copied from the training computer. This concerns 200 of 201 patients and 152 of 154 lesions. The program of section 4.6 must find these numbers again.
3. The results without the three test images stand beside the full results. No text says which of the provider's files is medically correct.
4. For the images in group 3, the reason is not known. No text gives a disagreement between the provider's files as the reason, unless new evidence shows it.
5. Protocol section 7.6 keeps both counts: 684 of 2,058 and 693 of 2,077. In the paper, the definition of the score cache in Section III-M is not shortened before Table S14 has been changed and checked.
6. The original record stays unchanged: 11 failed checks of 447, and 693 excluded result sets of 2,077 (684 of 2,058 in the three secondary analyses, 9 of 19 in the comparison with the historical scores).
7. This record is checked before the SHA-256 in field 3 is entered into the program that prepares the trainings. **This check is still open.**

## What the freeze means

1. The text named above is the protocol for the corrected analyses. The word "DRAFT" in its file name is part of the reviewed name and has no meaning after the freeze.
2. The file is not edited any more. A later change is a deviation. It is listed with date, reason and whether corrected results were already known.
3. By the records of the operator, no model had been trained or evaluated with the corrected labels when this record was completed, and no corrected result existed. The corrected label tables were made on the training computer on 23 December 2026. After that, the records hold these jobs there: the test of the job runner (two runs), the crop check, the test of the programs for the secondary analyses, the rehearsal of the tables, and one read-only diagnostic. None of them trained or evaluated a model with the corrected labels; the test of the job runner trained a small model on made-up data. The preparation run that makes the folder for the corrected trainings has not run. This statement rests on these records. The training computer was not searched again for it on the day of the freeze.
4. The results on the original labels were known when the protocol was written (protocol, section 1). This record is not a registration of an unseen hypothesis.
5. The freeze permits no training, transfer, change of settings, upload or submission. Each of these needs its own permission.

**Fixed together with the protocol:** the plan of the design test, `D0_DESIGN_r1_2026-12-24.md`, SHA-256 F6A508A70D1A53CEDDDEE153F5F37EE729D71BAB1C2BEF356DC6D1BC5842BD12 (protocol, section 7.2).

**This record is not edited after its technical check.** A correction needs a new record that names this one and the reason.
