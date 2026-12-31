# Protocols, deviation record and freeze records

This folder holds public copies of the study's analysis protocols, the deviation record of the fixed-model re-pairing test, and two freeze records. They state what was planned and which deviations were recorded; they are not evidence that each analysis followed its protocol. The manuscript describes them in "Prespecified Analyses and Deviations" and in Supplementary File 1 (Notes S2, S3, S8 and S9).

| File | Content |
|---|---|
| `D4_PROTOCOL.md` | fixed-model re-pairing test |
| `D4_DEVIATIONS.md` | deviations from that protocol, and the correction of one earlier statement |
| `CROSSEVAL_PROTOCOL.md` | cross-evaluation, with its two amendments |
| `CNN_CHECK_PROTOCOL.md` | convolutional check |
| `BUSBRA_PROTOCOL.md` | replication with the second ultrasound dataset (BUS-BRA); a departure is recorded at its end |
| `SEED_EXTENSION_RECORD.md` | later addition of seeds 2027 and 2028 to the last two analyses, which departs from both protocols |
| `PARTIAL_MATCHING_PROTOCOL_v3_frozen_cb87d12e.md` | partial label matching, as first recorded (191 lines) |
| `PARTIAL_MATCHING_PROTOCOL_v3_notes1_907a1fc3.md` | the same protocol with the first appended notes (213 lines) |
| `PARTIAL_MATCHING_PROTOCOL.md` | the same protocol, current file (220 lines) |
| `FREEZE_RECORD.md` | freeze record of the secondary protocols: version, time, confirmation and SHA-256 of each |
| `DIAGNOSTIC_PROTOCOL.md` | crop-placement (mask geometry) diagnostic, version 1, 4 November 2026 |
| `DIAGNOSTIC_PROTOCOL_v2_amendment.md` | amendment, written after the outcome of version 1 was read |
| `DIAGNOSTIC_PROTOCOL_v3_amendment.md` | second amendment and last attempt, written after the outcomes of versions 1 and 2 were read |
| `E3_E5_SCORE_CACHE_PROTOCOL_v0.3_DRAFT_2026-12-01.md` | original protocol of the permutation control, the 500 re-pairings and the bank variations. Its title says "draft"; it is the version that was in force |
| `S4_CORRECTED_ANALYSIS_PROTOCOL_DRAFT_r8_2026-12-25.md` | analyses with corrected labels, frozen on 25 December 2026. "DRAFT" is part of the frozen file name |
| `S4_FREEZE_RECORD_r1_2026-12-25.md` | freeze record of that protocol |
| `D0_DESIGN_r1_2026-12-24.md` | plan of the test of the scoring design, fixed together with that protocol |
| `VISUAL_CHECK_SUMMARY.md` | summary of the visual check of the 78 rebuilt mass crops: one reader, not a radiologist, not blinded |
| `CHANGE_RECORD.md` | every difference between these copies and their originals |

## Differences from the originals

- `SEED_EXTENSION_RECORD.md`, `VISUAL_CHECK_SUMMARY.md` and `CHANGE_RECORD.md` were written for this package. The other 16 files in the table are copies.
- Five files are byte-for-byte copies: the three of the crop-placement diagnostic, the protocol of the corrected analyses, and its freeze record.
- Eleven files differ from their originals in 46 lines in all. In these lines, the name of a tool, a path to an internal file, an internal label, or the name of a BUSI image or duplicate group was replaced. `../PROVENANCE.md` explains the terms "the internal reviewer" and "the assistant".
- Two of these eleven have further differences. `BUSBRA_PROTOCOL.md` has an entry appended after its last line. `D0_DESIGN_r1_2026-12-24.md` is given without one line of internal labels and without its last two sections, which held proposed wording for the protocol and points for the review.
- Hashes written inside the files refer to the originals. `CHANGE_RECORD.md` gives the SHA-256 of each original and of each copy.

## Notes on single files

- **Partial label matching.** Each earlier version is an exact beginning of the next one. The later versions only append notes. The two earlier file names carry the first eight characters of the SHA-256 of their originals.
- **Corrected analyses.** The protocol was written after the results with the original labels were known, and before any model was trained with the corrected labels. The date of the freeze rests on our own records; the protocol was not registered with an outside service. The freeze record says that its own technical check is still open. That check was completed on 25 December 2026 at 20:42 (UTC+03:00), before the first training.
- **Score-cache protocol.** Names of BUSI images and numbers of duplicate groups are replaced by descriptions, so the exact reduced banks cannot be rebuilt from this copy.
- **Literature evidence table.** `FREEZE_RECORD.md` also lists the protocol of a planned literature evidence table ("O6a"). The manuscript reports no such table, and its protocol is not in this package. The reminder at the end of the freeze record gives the position at the freeze, not what was done later.

## Working names in the files

| Name | Meaning |
|---|---|
| D0 | test of the scoring design |
| D4 | fixed-model re-pairing test |
| O2 | partial label matching |
| O3 | BUS-BRA replication |
| E3, E4, E5 | permutation control; analyses with 500 re-pairings; bank variations |
| S1 | stored scores: the scoring path of the score-cache protocol, and the first job that used it (original labels) |
| S4 | protocol of the corrected analyses |
| `Paper1/` | folder of the study's records |
| `results/`, `data/`, `checkpoints/` | folders of the study's code |
| "DECISIONS" | the project's decision log, which is not released |

## Records that the files cite

The files cite internal records that are not in this package, such as the original run manifest, the decision log, internal tables with image names, and the plan and cost files of the score-cache protocol. Of the crop-placement diagnostic, the separate data record holds counts only; its per-entry files, which hold identifiers of the dataset, and its overlay images are not released. `../ARTIFACT_AVAILABILITY.md` gives the status of each class of files.
