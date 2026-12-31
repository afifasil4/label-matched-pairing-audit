# Protocol for the corrected analyses: scientific rules (r8, 25 Dec 2026)

> **Status.** This text is the protocol only if a separate freeze record names its SHA-256. Without that record it is a draft. It replaces drafts r1 to r7, which are kept unchanged. The freeze record is written only when (1) the technical review has accepted this text and (2) the first author has adopted it. It must exist before the first training, because the training scripts write test results when they finish. This text permits no run, transfer or change of settings.

## 1. Purpose and history

1. This protocol repeats the affected analyses with corrected labels for 43 images in the CBIS-DDSM image tables (32 of 1,872 calcification images, 11 of 1,696 mass images). The 78 misplaced mass crops had already been corrected.
2. It is written **after** the results on the original labels were known. It fixes the rules for corrected results that do not exist yet. It is not the registration of an unseen hypothesis.
3. The CBIS-DDSM test sets were used in earlier work and are used again here.
4. The first author chose full correction (new training of all affected models) and the rule of section 8.1 on 23 December 2026, before any corrected result existed.
5. The estimands, the audit margin of 0.02, the pairing rules and the decision rules are those of the original protocols: fixed-model test, cross-evaluation, convolutional check, partial matching, BUS-BRA replication, and the score-cache protocol for the analyses with 500 re-pairings. Every analysis uses the seeds 2026, 2027 and 2028. The original protocols of the convolutional check and of the BUS-BRA replication had one seed (section 11). Changes are listed in section 11.

## 2. Data

1. **Labels.** Each image takes its label from the dataset's own record for the same lesion type, patient, side, view and abnormality number. MALIGNANT = 1. BENIGN and BENIGN_WITHOUT_CALLBACK = 0. No label is read from a folder or file path.
2. **Expected change.** Exactly 43 binary labels change:

   | | Training | Validation | Test |
   |---|---|---|---|
   | Calcifications | 20 | 6 | 6 |
   | Masses | 8 | 0 | 3 |

   Any other count stops the work. A change between the two benign codes without a change of the binary label is counted separately.

   The label check of 23 December 2026 on the training computer found exactly these changes: 35 from benign to malignant and 8 from malignant to benign. Eleven further calcification images (7 training, 4 test) changed only between the two benign codes. No image file differs from the inputs of the earlier runs of this revision. Inputs of all corrected analyses, by SHA-256:
   - calcification table: 71E2FFAB5908D22C9260685911FDB39181937BAFC1E41F5270FC9C15517E8E62
   - mass table: 1E28BA11BFD05E2D6C2BFB62717EE6CA1C2CCE914B78C6695CC9D42C10E76F27
   - list of CC/MLO pairs: D7F6775EC668095BFB69F15E87D16B933D84EC4263F5EF4B93B45C1E622A4F69

   The check compares our tables with the dataset's records. It does not verify the pathology itself or the position of the crops.
3. **Partitions.** Every patient stays in the original training, validation or test set. The split between training and validation had been balanced with the original labels; it is not drawn again. With the corrected labels, the most frequent label changes for 11 of 602 calcification patients and 1 of 691 mass patients in training and validation.
4. **Images.** No image file changes. Normalization values use training images only. The label check of 23 December 2026 recomputed them from the training images of both tasks, and they equal the saved values. Images and partitions stay the same, so they are not recomputed.
5. **Class weights and balanced sampling** use the corrected training labels. The weight of a class is the number of training items divided by twice the number in that class, as in the original code. The items that are counted are:

   | Models | Items counted for the class weights |
   |---|---|
   | All trained models outside the CC/MLO comparison | all training images of the task (1,382 calcification or 1,179 mass images), each with its own label |
   | CC/MLO comparison: concatenation, global cross-attention, trusted multi-view and the four ablations | the same: all training images of the task, each with its own label. Lesion pairs are not counted |
   | CC/MLO comparison: gated spatial cross-attention | no class weights; its loss is not weighted |
   | Late averaging | not trained |

   Class weights with the corrected labels (benign, malignant): calcifications 0.7747 and 1.4102; masses 0.9776 and 1.0234. With the original labels they were 0.7695 and 1.4277, and 0.9648 and 1.0379.

   No class weight comes from lesion pairs. The second row includes the images of the two training pairs that section 8.1 leaves out; each has a valid label of its own. These are the original settings, differences between methods included, and they are not changed. Balanced sampling is used only for the standalone models, over all training images of the task.
6. **Ultrasound.** Images, splits and labels stay unchanged. The label check of 23 December 2026 compared the label with the class name, the file name and the source folder in all 647 rows of the BUSI table. None disagreed.
7. **Dependency between the tasks.** In the original calcification tables, 28 training and 2 validation entries took their label from the mass test table. The corrected tables no longer do this. The history stays disclosed.
8. **Position of the mass crops.** On 24 December 2026, before the first training, this study compared the position of each of its 1,696 mass crops with the provider's own lesion crop.

   *Source of the files.* The comparison used the provider's files, downloaded again from the public archive to the training computer: the lesion mask and the lesion crop of each mass image (3,392 files). Every file had the MD5 value that the archive gives with it and the size of the study's copy. One request to the archive was answered with a server error (HTTP 500); its cause is not known. The program asked again, and all files then arrived whole. Ten mammograms had the SHA-256 recorded for the study's copies on 5 November 2026. Apart from these ten mammograms, the files were not compared byte for byte with the study's copies. The 25 further files for the examination at full resolution came from the same archive and were checked by their MD5 values.

   *Expected place.* For the 1,618 crops made from the lesion mask, the provider's crop was expected at the box around all marked pixels plus 20 pixels on each side, cut at the image border. This study had found this pattern in 32 images; no document of the provider is cited for it. For the 78 crops rebuilt from the provider's lesion location, that location is the expected place. Their agreement shows only that they still match it.

   *First comparison.* The rules and limits were fixed before the check. The limits are working limits of this check. They are not standards of the provider.

   | | Compared | Agree | Differ | Rebuilt crops among them (all agree) |
   |---|---:|---:|---:|---:|
   | Training | 1,179 | 1,176 | 3 | 57 |
   | Validation | 139 | 138 | 1 | 8 |
   | Test | 378 | 375 | 3 | 13 |
   | All | 1,696 | 1,689 | 7 | 78 |

   *Examination at full resolution.* The seven images that differ and 14 control images from 14 other patients were examined with their original mammograms. In all 21 images, the retained processing program gave the saved crop again, without a difference in any pixel. All 14 controls fitted. The exact version of the processing program that made the original crops is not recorded, and the other images were not tested in this way.

   Each of the seven images was put into one of four groups:

   1. **Our own processing is shown to be the cause.** All of these must hold: the file that was read is the lesion mask of this image; the original processing rule, applied to this mask, gives the saved crop; marked pixels outside the provider's lesion crop made our box larger; the marked pixels inside it fit the provider's crop within the limit of the plan, and they are more than half of all marked pixels; a shifted or mirrored mask is excluded as the explanation; and no mask of another lesion on the same mammogram fits.
   2. **The two provider files are shown to disagree.** Our processing is excluded as the cause, and it is not known which of the two files is right. If a marked area crosses the border of the provider's crop, this group needs a named kind of disagreement (a shifted or mirrored mask, or the mask of another lesion). Without one, the image belongs to group 3.
   3. **The reason is not known.** The check cannot decide between groups 1 and 2.
   4. **No disagreement.** The first comparison showed a difference, but the examination at full resolution shows that the crops agree.

   | Group | Training | Validation | Test |
   |---|---:|---:|---:|
   | 1 | 0 | 0 | 0 |
   | 2 | 1 | 0 | 0 |
   | 3 | 2 | 1 | 3 |
   | 4 | 0 | 0 | 0 |

   No image was left without a group. None of the seven is among the 43 images with a changed label or the 78 rebuilt crops.

   - *Group 3, six images:* one connected marked area crosses the border of the provider's crop. No shifted or mirrored mask and no mask of another lesion on the same mammogram explains it.
   - *Group 2, one image:* all marked pixels lie inside the provider's crop, but they are 36 to 62 pixels away from its four sides instead of 20. No choice of marked areas gives this crop, also not with distances of 10 to 30 pixels. No kind of disagreement could be named.

   **Consequences.** No crop is changed. The paper names the number of images in each group and does not call an unknown reason a disagreement between the provider's files. Section 4.6 applies to the three test images. The calcification crops were not checked, because no mass image is in group 1. The paper says that the check covers the mass crops only.

   **Limits.** No radiologist looked at the images. The check does not show which of the two provider files is right, or that a lesion or a diagnosis is right.

## 3. Models

1. **Retrained:** every model that used a CBIS-DDSM label for training or validation. Count: 108. The exact list is `ROUTE_A_108_TRAININGS_r1.csv`, SHA-256 B5A417AA2A61122B59BBED84B41921D7F691B18B9CAFF0507181C75E4974CEFA.

   | Block | Models | Count |
   |---|---|---|
   | 1 | Standalone mammography (6); opinion fusion (6); concatenation and trusted multi-view with BUSI (24); MobileNetV3 (12); concatenation with BUS-BRA (12) | 60 |
   | 2 | CC/MLO comparison, four main methods, both tasks | 24 |
   | 3 | CC/MLO comparison, four ablations, both tasks | 24 |

   Inside block 1, the order is the order of the table. The order is for execution only. It does not depend on results, and every model of the list is reported.
2. **Not retrained:** ultrasound-only models. They used no mammography label.

   Late averaging is not trained. Late averaging, the CC and MLO single-view rows and A_M use the corrected standalone mammography model of the same task and seed. For each of these results, the report gives the file and the SHA-256 of every model that was loaded, and the mammography model must be one of the six standalone models of the list in 3.1. A result that used any other mammography model is not valid and is not reported as a corrected result.

   The ultrasound models are not trained again. For BUSI they are the three models of the earlier analyses. For BUS-BRA they are the three models trained in the three-seed runs of this revision; the older BUS-BRA model (seed 2026) of the submitted version is not used. SHA-256 of the six model files:

   | Images | Seed | SHA-256 of `best_model.pt` |
   |---|---|---|
   | BUSI | 2026 | E5E0EC72D1F58E22E6F171B9540E381266608687B252C961CB097E2506AC61EB |
   | BUSI | 2027 | 8A5667F3D367D2313FF411C11B1E482429683EFB69327F1EBFDA94F3EC211358 |
   | BUSI | 2028 | 094E6D62EE6811AA103AAAE817023CDCD76AC4C918B61912DB48AD861AA5C94A |
   | BUS-BRA | 2026 | 49DF4F6311FA9E4E169FDF6DC7803C047564F5B3E5845F852306D5FC06485412 |
   | BUS-BRA | 2027 | 45F6348410E8FB51EA1561E0D904830640423E75A105E68129269F524F719438 |
   | BUS-BRA | 2028 | 57C1EB6D6047D571650C80CC172DB8D9AEB9BD87AE150A88A2DAC11F71ECABCF |
3. **Configuration.** Seeds 2026, 2027 and 2028. Every model repeats the recorded settings of its original configuration. In the CC/MLO comparison the batch size is 8 for the gated spatial cross-attention model and 4 for the other seven trained methods, as in the original runs. All models use one code version and one computing environment.

   **Code:** the program files of the three-seed runs of this revision (start manifest, SHA-256 F749172B480B0B5D516885D2EF48DBB43747093F799E7C7255FC0F0F0702E03D) with these changes only:
   - the pair loader leaves out the discordant pairs (8.2): `ccmlo_loader.py`, 5046AD339A62F863B68FFE768001A34E3EA339C7CA206C970B50DBC958CA0851;
   - the job runner follows the restart rule (3.6): `run_queue.py`, 435CA8EE6DCC1B91A17C3F169BA0E0DFFF4A3539F1D5615FB04F90811184616E, and the new file `queue_recovery.py`, C79D9227C3D2D4561297ED1DA7642E6E97E55F55FFF85EFB2D1390ECEE197109;
   - the start file names the new folder: `start.ps1`, 982BA9FA522E58E67C05F12A978F6DBC18D82556BED37F080A9DAC4850850032.

   No training, model or loss program is changed. Every file of the run folder is compared with its SHA-256 before the first training, and the work stops if one differs.

   **Evaluation programs.** Those of the main analyses are the programs of the three-seed runs (compared by SHA-256). The programs for the fixed-model test, the cross-evaluation, the single views, the CC/MLO comparison, the partner-only control and the batch check are used unchanged. Four programs are new or changed. They are fixed before the first training:
   - partial label matching: its list of evaluations and their number, and a second result file with the 40 evaluations of the original analysis (4.7): `eval_partial_matching.py`, 2116F87CE13B345A7D07D68FCF009C1F6EA844807CB05905CBA90A53AE2BF389;
   - the comparison of the identities of the CC/MLO lesions: it reads the accepted list of pairs (2.2) in place of the original record, and it is called once for each task. Its checks are the same: `ccmlo_ordered_ids.py`, 15EEB2A64CB9E7CBEB3B0E3977781A1EBE5DD29DD6CAF6208B6D418538054B1A;
   - a small starter for the partner-only control with BUS-BRA: it runs the unchanged program for one seed and gives the result file the name of this seed: `leakage_busbra_by_seed.py`, B32EA7CCFED5A7F4ED25C3BF0E265F40DFD261271A5EE400D17BDDD2C201D3CE;
   - a small program that draws the probe cases of the batch check (4.7): `draw_probe_cases.py`, 61F30FB2D8562F655585BC1A25C997ECBDF08FB00C36BBAE4FE719C2EE2D6770.

   Further programs come later. Each is recorded with its SHA-256 before it is used on corrected models:
   - the program for the results without the affected test images (4.6);
   - the program that calculates the values of 4.4 and 7.3 from saved scores;
   - the program that makes the tables;
   - the programs of the score cache (7.1). Two of their files are the original ones, unchanged: `s1_stats.py`, D3B2E03C73EB2DA2014C9CA650E42E1636084AD15E169B1B76185258FA121370, and `s1_maps.py`, 28D4A84362F8B9F87EDA4A995DAB4FA1BAB1E128794D9EB1030B31B0CAED870F. The hashes of the two corrected tables are set in memory only; the files are not changed.

   The job list has 108 evaluation steps after the last training. That this number equals the number of trainings is a coincidence. They are: late averaging (12) with an identity pass for each (12), in which the saved models score the test cases a second time, the files of each row are recorded, and every saved score must be matched within 10⁻⁶ (cases whose scores are equal within 10⁻⁶ cannot be told apart in this way); cross-evaluation with BUSI (42) and with BUS-BRA (18); the fixed-model test (6); the partner-only control (4); the CC/MLO comparison with its identity checks (12); the batch check and partial label matching (2). Their commands, outputs, limits and needed files are fixed before the first training: `ROUTE_A_108_EVALUATION_STEPS_r1.json`, E75ABCB4E2E96C7BED758CEF469C93093422C60AB0DF5A93FEAA8BE1143214B2.

   **Software:** Python 3.11.9, PyTorch 2.9.1 (CUDA 13.0), torchvision 0.24.1, timm 1.0.24, NumPy 2.4.2, pandas 3.0.0, Pillow 12.1.0 and scikit-learn 1.8.0. Every training records its own versions.

   **Gated spatial cross-attention (six models).** They are trained with the script that trained these models in the earlier runs of this revision: SHA-256 F2A1960AD7180D37E76192B6F9677C4E768871142141E9DA90F137465C302F97, the same value as in the start lists of the two earlier sets of runs of this revision. This script also contains code that is not part of this study, so it cannot be released as it is. If a reduced copy is made for the release, it is compared with this script in a short run after the trainings, and the outcome is reported. No reported model is trained with the reduced copy, and the comparison changes no reported result.

   **Known differences from the 30 original calcification models that are trained again:** no training setting differs among those that both records contain. Options that were added to the scripts later stay at their default values. The checkpoints of the July ablation runs were deleted after evaluation; this time all checkpoints are kept. The code version of the 30 original runs, most of their library versions and the image files they read cannot be established from their result files.
4. **Start and selection.** Every training starts fresh in an empty folder. It keeps the first epoch with the highest validation AUROC. Operating thresholds, where used, come from the validation set. No threshold is fitted on test scores.
5. **One fit per configuration.** No extra seed, no tuning, and no second fit because of a result. A model that performs poorly is reported. The competence limit of 0.65 (own-rule test AUROC) applies where it applied before: the convolutional check and the BUS-BRA concatenation models.
6. **Interruption.** A training may be started again only if the records of the computer fit a power loss: the computer stopped without a recorded planned shutdown, crash code or use of the power button, and, as far as these records show, the training was running until then. Before anything continues, the finished outputs, the code, the inputs and the pretrained weights are compared with their recorded SHA-256 values. The decision to continue uses no loss, score or result.

   The partial output is moved aside and kept unchanged. The same training then starts again from its first epoch, in an empty folder, with the same seed, inputs, code and settings. It never continues from a partly trained model. We do not claim that a restarted training gives the same final scores as one that was never interrupted.

   A hard reset, or a crash that leaves no code, can leave the same records and is treated in the same way. The paper therefore says that the records fit a power loss, not that a power loss was proven.

   A training counts as finished only when all its expected output files are present and verified; a summary file alone is not enough. Finished trainings are not repeated. Every restart is recorded and reported. An interrupted evaluation is handled by the same rule: its partial output is moved aside and kept, and the same evaluation starts again from its beginning. Finished evaluations are not repeated. The work stops for review after a software, numerical or data error, after an interruption that does not fit these records, and when a fourth restart in a row would be needed without a newly finished training. The exact rule is the code of `queue_recovery.py` named in 3.3.

## 4. Main analyses: direct scoring, 50 re-pairings

1. **Where:** Tables 4 to 8, Supplementary Tables S1 to S5 (corrected rows), Supplementary Table S12, panel A, and a new supplementary table for the partner-only control with BUS-BRA.
2. **Pairing.** The label-matched, label-independent and counter-class maps come from the original rules and random seeds, applied to the corrected tables. With corrected labels, label-matched partners can change, also for images whose own label did not change. Label-independent maps do not use labels. All maps are saved during the run.
3. **Estimands.** A_L, A_R (mean AUROC over the re-pairings), D = A_L − A_R, A_M (standalone mammography model of the same seed), A_R − A_M; the partner-only AUROC minus A_M; and, in partial matching, A(p) and Δ(p).
4. **K = 50 from the start,** set explicitly in every evaluation, for both tasks. In the first fixed-model run, 20 re-pairings gave a Monte Carlo error of 0.0087. With 50, it stayed above 0.002 in the original fixed-model runs, and we expect the same here. The achieved error is reported for each evaluation, also where it exceeds 0.002. The program of the partner-only control does not save this error. It is calculated from the saved pairing maps and the saved ultrasound scores with the same formula. This calculation must first give the saved mean again, within 10⁻¹². It also writes the partner-only score of every test case under every map (10.3).
5. **Intervals.** Patient-cluster bootstrap: 5,000 valid replicates, generator seed 20261007, the same patient draws for every condition, percentile 95% and 90% intervals. They are conditional on the fitted models, the ultrasound bank and the maps. A_L rests on one label-matched map per model.
6. **Results without the affected test images.** The crop check left three mass test images in group 3 and none in group 2 (2.8). These three images are left out together. All three are benign by the corrected labels. The analysis is made for the mass results only, because the calcification crops were not checked.

   1. *List of images.* The list of affected images was fixed on 24 December 2026, before the first training. It stands in two internal tables of the check, SHA-256 532654FD40B8CCE77701AD256F43D68353E213614D358BB6CFDA5CF22BE50653 and C54F269BCB232E0A49DC2815FDD288B769CD20BC8F5F5B79DD0D75A1CBE05F1F. It does not depend on any result and is not changed later.
   2. *Which results.* All results for masses in the main analyses (point 1), for each model and seed. The secondary analyses with 500 re-pairings are not repeated.
   3. *Same scores and maps.* A separate program reads the saved scores and pairing maps of the main analysis and removes the rows of the affected images. The scripts that generate pairing maps are not run on a shortened table: they draw the maps for the number of cases they receive, so the remaining cases would get other partners and, in partial matching, other random numbers. With the separate program, all other cases keep their partners in every map and their random numbers. The ultrasound bank does not change. No model is trained or scored again, and no new map is drawn. The standalone mammography result is computed on the same remaining images. As a check, the program must first reproduce the main results within 10⁻¹² when no row is removed.

      The program finds each of the three images exactly once in the corrected test table and in the score file of each fixed-model test, and takes its case number from there. In every other score file, map and mask of a single-image analysis, the number of rows must be that of the full test set, and case numbers, patients and labels, where the file holds them, must be those of the table. Exactly three rows are left out of each. In the CC/MLO comparison, the program must find two affected lesions and 152 remaining ones. Otherwise it stops.
   4. *CC/MLO comparison.* A lesion is left out if the CC or the MLO image of the pair is affected. It is left out of every row of the comparison, also of the row that uses only the other view, so that all rows keep the same lesions. This concerns two of the 154 test lesions, so 152 remain. Neither of the two is the lesion that section 8.1 removes. The third image belongs to no lesion of the comparison. The number 152 was found by subtraction; the program must find it again (point 3).
   5. *Patients.* The bootstrap resamples the patients who still have at least one image, or in the CC/MLO comparison at least one lesion. By the record of the check, 200 of the 201 patients remain: one patient has no other mass test image. The program must find this number again. A patient with other images stays, with these images.
   6. *Intervals.* The bootstrap part of the original scripts is used unchanged: method of point 5 of this section, generator seed 20261007, 5,000 valid replicates, the same draws for all conditions. Because one patient drops out, the draws are not the same as in the main analysis. For the CC/MLO comparison, the program reports the number of remaining patients. The change between the full and the reduced result is given as a difference of two estimates, without an interval. The Monte Carlo errors are calculated again from the AUROCs of the remaining cases. In partial label matching, the expected label agreement uses the class counts of the remaining images (147 of 375).
   7. *Reading.* The categories of section 5 are also given for the reduced results. The full results stay the main results. If a category differs, or an interval of the partner-only control or the CC/MLO comparison moves to or from lying wholly on one side of zero, the main text names the comparison and says that it depends on these test images. No other conclusion is drawn.
   8. *Reporting.* Full and reduced results stand side by side, with the number of images, patients and malignant cases in each. They are reported whatever they show.

      | Mass test set | Images | Patients | Malignant |
      |---|---:|---:|---:|
      | Full | 378 | 201 | 147 |
      | Without the three images | 375 | 200 | 147 |
   9. *Limit.* The analysis shows only how much these test images influence the results. It does not show which file is right. It cannot answer the question for the affected training and validation images: they stay in the training and in the choice of the checkpoint, and their influence is not measured. The paper says so.
   10. *Checks and limits.* The checks of section 7.3 and the competence limit (3.5) are judged on the full test set only. A result that is marked, withheld or below the limit there is treated in the same way here.
7. **Partial label matching.** All 48 mammography–ultrasound evaluations with BUSI partners are analysed: opinion fusion (6), concatenation and trusted multi-view (24), late averaging (6) and MobileNetV3 (12). The original analysis had 40, with MobileNetV3 at seed 2026 only. The grid of p, the assignment draws, the estimands and their Monte Carlo errors are those of the original protocol. The assignment draws depend only on the task, the replicate and the number and order of the test cases, which do not change. The expected label agreement is computed again from the corrected class counts (129 of 326 and 147 of 378).

   *Batch check first.* Before any intermediate value is computed, the original check is repeated on the corrected models with the same identities, on the computer that made the corrected scores: concatenation and trusted multi-view, label-matched, seed 2028; opinion fusion, MobileNetV3 (label-matched) and late averaging, seed 2026; both tasks. The original criterion stays: no score change above 10⁻³ and no changed relation between two scores. It applies only to this check. The limit of 10⁻⁶ in section 7 applies to the score cache and is not replaced by it. If a model class fails, the original rule for that case applies: the curves of that class are computed by direct scoring and are labelled so. No program for this direct scoring exists today. If it is needed, it is written and reviewed after the failure and run as a separate job, with the same assignment draws, partners and estimands. A_L and A_R of the main analysis stay as they are. Until its result is accepted, the curves of that class are listed as withheld. The program for partial matching stops as a whole after such a failure. The curves of the classes that passed follow after the review, by the unchanged rule.

   *Probe cases.* They are drawn again by the original rule from the corrected tables (2.2). For each task there is one random generator, `default_rng([20261009, 99, t])`, with t = 0 for calcifications and t = 1 for masses. It draws first 16 of the benign and then 16 of the malignant test images, each time with `choice(…, 16, replace=False)`. The images of a class are given to it in the order of the test table. The 32 drawn images are then sorted by their place in the test table. The NumPy version is that of section 3.3. Tables, rule and random seed fix the list completely. It is drawn when the run folder is made, before the first training, and its SHA-256 is reported. As a test of the program, the same rule must first give the original list again from the original tables.

## 5. Decision rules (unchanged)

| Question | Rule |
|---|---|
| Label-associated inflation | 95% interval of D above 0 |
| Material inflation | lower 95% bound of D above 0.02 |
| No inflation of that size | 90% interval of D inside ±0.02 |
| Inconclusive | neither of the two rows above |
| Return to standalone performance | 90% interval of A_R − A_M inside ±0.02 |
| Dependence on the ultrasound input | an output under L and R_1 differs by more than 10⁻⁶ for some case, while the absent path and the bypass paths agree within 10⁻⁶. The size of the largest change is reported |
| Convolutional check and BUS-BRA replication | the original rules for the full pattern, each seed separately |

*Categories of D.* The category has two parts. The first is material inflation, no inflation of that size, or inconclusive. The second says whether the 95% interval lies above 0, contains 0 or lies below 0. A decision on D has changed if one of the two parts changes.

*The word "inconclusive".* The original protocol of the fixed-model test says only "Neither". The paper reads it as in this table. The script of that test stores a flag with another reading: there, a result whose 95% interval lies above 0 is never inconclusive. The two readings differ only if the lower 95% bound is above 0 but not above 0.02 and the 90% interval is not inside ±0.02. The stored flag is not used.

**Changed decision.** A decision has changed if its category in this table differs between two stages for the same task, model, training rule and seed. For the partner-only control and the CC/MLO comparison, it has changed if the 95% interval moves to or from lying wholly on one side of zero. Every change is listed, in both directions. The absence of a change is not evidence that the labels had no effect.

## 6. Secondary analyses: score cache, 500 re-pairings

1. **Permutation control (E3).** For each selected label-matched map, the partner occurrences are permuted 500 times among the test cases. Every permuted map is checked: same partner images, same multiplicities, same class totals.
   - A_S = mean AUROC over the permutations; D_S = A_L − A_S.
   - **New:** D − D_S = A_S − A_R, computed inside each of the same patient draws, with a percentile 95% interval. A positive value means that the AUROC falls less when the selected partners are only reassigned than when partners are drawn from the whole bank. It has no margin and no verdict.
   - **Monte Carlo error of A_S − A_R:** √(SE_S² + SE_R²). SE_S and SE_R are the standard deviations (ddof = 1) of the 500 per-map AUROCs under the permutations and under the re-pairings, each divided by √500. The two sets of maps come from separate random generators, `default_rng([20261130, t, s, k])` and `RandomState(1000 + k)`, and an equal index k has no meaning. They are therefore treated as independent, without a covariance term. This is the original rule for map sets that are not paired. A_L comes from one fixed map; it cancels in D − D_S and adds no Monte Carlo error. The error is conditional on the fitted model, the label-matched map and the bank, and is reported separately from the patient interval.
   - The realized label agreement of the permuted maps is reported.
   - The control is conditional on the selected partners. Label agreement and other case–partner compatibility change together. It is not a causal decomposition.
2. **500 re-pairings (E4).** A_R, D and partial matching over the full grid, with the achieved Monte Carlo error of each endpoint. Contrasts that share maps, such as Δ(p), use the paired per-map differences. Any value above 0.002 is listed.
3. **BUSI bank (E5).** (a) Without the three complete groups that hold unresolved similarity candidates; (b) without the three candidate images only; (c) each of the 44 groups left out in turn. Models: concatenation, trusted multi-view, late averaging and partner-only. The result without the group that holds 9 of the 20 malignant images is always stated. The leave-one-out changes are descriptive and have no intervals. For each reduced bank, the change against the full bank is given with its combined Monte Carlo error, √(SE_full² + SE_reduced²), without an interval.
4. The results with 50 and with 500 re-pairings are never combined in one range, table or contrast without a label.
5. *Intervals and categories.* The 95% percentile intervals are those of the original protocol. For D, the 90% interval from the same patient draws is saved as well. It is used only to compare decisions in 7.5. The results of this section get no category of their own: the categories of section 5 belong to the main analyses with 50 re-pairings, as before.
6. *Programs.* The estimators, the patient draws and the rules of the maps are the original program files, unchanged. A second, separately written program calculates every number again in another way, and both must agree within 10⁻¹². Both use the same maps, score tables and rule for the patient draws, so an error in one of these would not show in their agreement. Before a corrected score is used in these analyses, the second program must give all 1,374 accepted original results of these analyses again within 10⁻¹², and the program with the original files the 140 of them that are marked "both" in the list `S1_KNOWN_ANSWERS_r1.csv`, SHA-256 D1E92C3ADDE7E932D3709B274574CA9DA3A2C5532D130083B7DD38781660B019. The excluded original results are not calculated in this test. So 30 of the 84 planned evaluations have no accepted original number: late averaging and the partner-only model with the BUSI bank (both tasks, 12); opinion fusion with BUSI partners (calcifications, 6); concatenation with BUS-BRA (calcifications, 6); and late averaging and the partner-only model with BUS-BRA (masses, 6). For these 30, the numbers rest only on the agreement of the two programs. A disagreement stops the work for a review.

## 7. Numerical checks and what a failed check means

1. **Criteria (unchanged).** Absolute score difference at most 10⁻⁶. For complete labelled score vectors, no changed positive–negative ordering and no created or broken tie. Repeats with the same layout must agree bit for bit. No tolerance is relaxed, no score is rounded and no check is repeated to obtain a pass. For the bypass path, only the size of the difference decides, as in the original protocol. Its order and ties are reported.

   **What is compared.** One named seed-2026 model per computation type and task is compared with direct scores: on 15 fixed maps for each of the five BUSI types and on 9 for the BUS-BRA type. The direct scores come from a separate process that takes the test cases in the order of the map. The single scores behind the separable paths (late averaging and partner-only) are compared for every image, and the two paths also on two maps per task and bank. Repeats with the same layout are sampled in every cache. In this analysis, the named models are the corrected models with the same identity. These sampled checks do not prove agreement for every model, map or layout. The report lists every model, seed and map that was compared directly, and says that the others were not. The original protocol also had 48 small layout probes, with 34 or 38 scores for each named model. They are not repeated. In the new layout, the direct scores of the fixed maps give every compared case a model run with other cases, with 2,934 to 5,670 scores for each named model.

   **Layout.** In the score cache and in these direct scores, every model run holds exactly eight items. If the number of items is not a multiple of eight, the last run is filled with the first items of the same table or map. The outputs of these added items are recorded and never used as scores. Partner-only and late averaging use one stored score per image. Two separately written programs score every image once and build this lookup, and their agreement decides. The original layout, with a shorter last run and a new score for every occurrence of an image, is compared as well. That comparison is reported in full and does not decide.

   **Reason for the layout.** In the original checks, each of the 16 broken ties joined two test cases with the same ultrasound image, and one of the two was in the shorter last run. The size of the run would explain this, but it was not tested alone. The layout was changed after the original failures were known and before any corrected score existed.
2. **Design tested first.** This scoring design is tested on the original seed-2026 models before the corrected models are scored for the secondary analyses. The plan of this test, with its runs, limits and injected faults, is fixed together with this protocol: `D0_DESIGN_r1_2026-12-24.md`, SHA-256 F6A508A70D1A53CEDDDEE153F5F37EE729D71BAB1C2BEF356DC6D1BC5842BD12. The limits are those of point 1. The fixed maps are also scored with other neighbours in each run, because two programs with the same runs could share an error that depends on the neighbours. The test reports differences, order and ties, and no AUROC. It does not replace the checks of the corrected models, and it does not establish the exception in point 5. A failed test stands. The secondary analyses then stop for a review, and the main analyses stay on their own checks (point 3). A later change of the scoring design is reported as made after corrected test results existed.
3. **Main results stand on their own checks.** A failed check of the score cache does not remove a main result, unless it shows a fault that both share. The original provenance checks are kept. Each compares the AUROC under the model's own original test pairs with the value that the training script reported for the same pairs and scoring path. The limit is 10⁻⁶ and is never widened. The handling of a failure stays as in each original protocol:

   | Analysis | Compared | If the check fails |
   |---|---|---|
   | Fixed-model test | output described as mammography-only, label-matched pairs of the model's seed | the work stops and the mismatch is reported (the script records the outcome; the job list makes the stop) |
   | Cross-evaluation | fused output, the model's own test pairs | the mismatch is reported. The evaluation script marks the result as not valid for interpretation |
   | Convolutional check | fused output, the model's own test pairs | reported as a deviation. The evaluation script marks the result as not valid for interpretation |
   | BUS-BRA replication | fused output, the model's own test pairs | the actual difference is reported and the cell is not interpreted |

   In the job, every failed check of this point stops all further steps for a review. The review looks for the cause and decides about the next step. It does not change a limit, does not remove the failed check and does not repeat an evaluation to obtain a pass. The table and the points below then say how the result is reported.

   - *Fixed-model test.* The script writes its results also when the check fails. The job list therefore reads the recorded outcome after each evaluation. Values from an evaluation with a failed check are not used as results.
   - For a model trained with label-independent partners, its own test pairs are a separate label-independent draw. They are not the label-matched map and not one of the 50 re-pairings.
   - The reported training value is never compared with an average over re-pairings. A_R and D have no counterpart in the training report.
   - If the matching pairs or scoring path are missing, this is reported as a gap in provenance, not as a passed check.
   - *Standalone mammography models, labels.* The script of the fixed-model test also records whether the labels saved with the standalone model equal the test labels in use. If they differ, the work stops: the model was then not evaluated on the corrected table (3.2).
   - *Standalone mammography models, scores.* The original fixed-model protocol also asks that the recomputed test scores equal the saved ones exactly; its script used the limit 10⁻⁶. In the original runs this check failed in all six models. Their saved scores came from another software environment. This fits the failure, but it was not tested alone. Later in this revision, three mass models were trained again with corrected crops and the original labels, on the training computer and in its environment. They passed the same check, with a largest score difference of 0. There is no such result for calcifications. The check is repeated here, and its limit is not changed. A failure is reported as a deviation, with the largest score difference and the AUROC difference, and every endpoint that uses A_M is marked. A marked endpoint is interpreted only if the recomputed and the saved scores show no changed positive–negative ordering, no created or broken tie, no changed AUROC and no changed decision. This comparison uses the saved scores of the training and the recomputed scores of the evaluation. Both are saved, so no model is scored again. Until it is accepted, a marked endpoint is shown with its mark and is not interpreted. Results that do not use A_M, such as D, depend on their own checks.

   *How such results are shown.* Fixed-model test with a failed check: the reason stands in place of the numbers. Cross-evaluation, convolutional check and BUS-BRA replication: the numbers of a run that is not valid for interpretation stay in the table of the single runs, with a mark; the note gives the reason and the difference. The same holds for a run below the competence limit (3.5), which is reported in full as such. No run of these kinds enters a range, a count or a verdict. The text names it. A range over the other runs is given only with their number.
4. **Default for the secondary analyses.** A failed check stays a failed check. The dependent results are excluded from the prespecified secondary results at all three seeds. What depends on a check is fixed now. A failed fixed map excludes every result of this type of model, output, task and bank, for both training rules; the BUSI bank and its reduced versions count as one bank here. A failed lookup excludes partner-only and late averaging for this task and bank. A failed bypass check excludes the two control rows of opinion fusion for this task. A failed repeat or a failed comparison of single scores excludes every result that reads this score table. In the job of the secondary analyses, a failed check does not stop the other calculations; a wrong file, a missing score or a changed input does.
5. **Flagged reporting, one narrow exception.** If the only failure is a score difference above 10⁻⁶, an excluded result may be shown in a separate, clearly marked table when all of these hold:
   - inputs, model, labels, case identities and every other check are correct;
   - for the comparisons that this result uses, and not only for the maps of point 1, the cache and independent direct scores show no changed positive–negative ordering, no created or broken tie, no changed AUROC and no changed decision;
   - the measured score differences and the coverage are reported, also when unfavourable.

   For D, "decision" means its category in section 5, computed once with the cached and once with the direct scores. For A_S, D_S and D − D_S, which have no category, it means whether the 95% interval lies wholly on one side of zero; for A(p) between the end points, which has no interval, only the other conditions apply.

   Agreement after rounding is not enough. Only affected results for which the exception is sought are compared; there is no second scoring of everything. The checks of point 1 cover seed 2026 only, so a result at seed 2027 or 2028 needs its own direct comparison. A passed check at seed 2026 does not clear a result at another seed. If a tie was broken, an ordering or a decision changed, or the comparison was not made or is unclear, the result is withheld and the limitation is explained. Flagged results are not evidence of equal rank with the others and support no main conclusion.
6. This rule was written after the original failures were known. It does not apply to them: the 11 failed checks of 447 and the 693 excluded result sets of 2,077 stay as recorded. The 2,077 sets are 2,058 sets of the secondary analyses of section 6 (684 excluded) and 19 comparisons with the historical scores (9 excluded). This comparison does not apply to newly trained models. The corrected secondary analyses therefore plan 2,058 result sets.

## 8. CC/MLO comparison

1. In three mass pairs (two in training, one in the test set), the dataset records a different pathology for the two views. These pairs have no single label and are left out of the paired comparison only. Their images stay in the single-image mass analyses, each with its own label.
2. **How the pairs are left out.** The original pairing code gives each lesion the most frequent label of its images. With one benign and one malignant view, it would take "benign" without a warning. With the original labels this case could not occur, because both views had the label of the same first record. For this analysis the code is changed at this one point: a lesion whose images do not all have the same label is removed **before** a pair label is formed. No majority or tie rule is used. The removed lesions are listed. The work stops unless exactly two mass pairs in training, none in validation and one in the test set are removed, and no calcification pair.

   The preparation of the corrected tables wrote a list of the kept lesions (2.2). Before the first CC/MLO training, the output of the changed pairing code is compared with that list row by row, for all three partitions and both tasks. Every kept lesion must have exactly one CC and one MLO image, both with a label and with the same label. The lesions, the images of each view, the labels and the order must equal the list. Any difference stops the work. The pairing code does not make these checks itself.
3. Within a task, every row of the comparison, including CC view, MLO view and late averaging, uses the same test lesions in the same order and the same patient draws. The accepted list holds these numbers of lesions (left out under 8.1 in brackets):

   | Task | Training | Validation | Test |
   |---|---|---|---|
   | Calcifications | 618 (0) | 72 (0) | 137 (0) |
   | Masses | 476 (2) | 58 (0) | 154 (1) |

   The numbers come from the label check of 23 December 2026. The changed pairing code has not been run yet; the comparison in 8.2 must confirm them.

   All rows use the changed pairing code. The comparison program reads its list of lesions from the original identity program, which is run again on the corrected tables first. Before it, a further program (`ccmlo_ordered_ids.py`, 3.3) compares the observed test lesions of all 48 trained models and of the single-view files with the accepted list, row by row: the CC file, the MLO file and the label. A mismatch stops the job. The comparison program stops if the sequence of labels in a row differs from this list. This compares labels, not identities. The identities rest on this further program for the test lesions, and on the comparison in 8.2 for all three partitions.
4. The training units differ (lesion pairs or single images), and so do the batch size and the use of class weights (2.5, 3.3). The paper says so and does not assign differences between the jointly trained methods to their architecture alone.
5. The match between views on sides with several abnormalities is assumed from the abnormality numbers. It was not verified anatomically.
6. The count over all 48 method, seed and task combinations is written only when all 48 are finished and checked. No original value is used in it.

## 9. Comparison with earlier results

1. Three stages: submitted; corrected crops with original labels; corrected crops with corrected labels. For calcifications the middle stage does not exist. No old run is repeated to fill it.
2. The comparison uses results with 50 re-pairings from the same analyses and seeds. For partial label matching, it uses the 40 evaluations of the original analysis.
3. The stages differ in labels, partner lists, new trainings, computer and, where verified, code and library versions. For late averaging and the partner-only control with BUS-BRA at seed 2026, the ultrasound model also differs from the one of the submitted version. No difference is called the effect of the label correction.
4. The original results are kept: a compact appendix for the submitted mass and calcification rows, Tables S15 to S19 for the analyses with 500 re-pairings on the original labels, and the post hoc results as a separate group. None of them is combined with a corrected result. The twelve cross-evaluation runs whose weights were lost stay identified in the historical tables.

## 10. Reporting

1. Every planned result is reported, whether favourable or not, for each seed separately. No result is pooled across seeds or tasks. One table also shows a mean over the three seeds: Table 7, next to the range over the seeds. This mean is a description. It has no interval and enters no decision. Supplementary Table S2 gives every seed separately. A result that is withheld under section 7 is listed as withheld, with the reason. For every analysis, the report gives the number of eligible, computed and withheld results, the checks that applied, and what can still be concluded.
2. If a decision changes, the abstract, the discussion and the conclusion change with it.
3. Saved for every model: checkpoint, code hash, recorded arguments, library versions, training history, best epoch, source of any threshold, class weights, pairing maps, case identifiers with each score, per-image partner-only scores, and the number of restarts. The paper describes the settings of the new models only after these arguments and code hashes have been checked.
4. No claim of clinical benefit, prevalence, superiority or equivalence follows from these analyses.
5. *Also reported, as the original protocols ask.*

   - *Counter-class partners.* The AUROC for each cross-evaluation with BUSI (42) and with BUS-BRA (18), and for the nominal mammography-only output of the six opinion-fusion models. Diagnostic only.
   - *Opinion fusion in the setting for both inputs.* Its AUROC with the label-matched pairs. Context only. This is another output than the nominal mammography-only output, to which the fixed-model test and its decision rules belong. The two outputs never share a column or a range.
   - *Partial matching, at each p.* The expected share, and the mean and range of the realized share over the 50 replicates, for the cases under the label-matched rule and for the partners with the same label. A(p) with its 95% interval and its Monte Carlo error.
   - *Batch check, for each of the ten checked models.* The maximum and the median absolute score change; the number of changed relations between two scores; the largest AUROC change on the probe cases; passed or failed. Separately, the largest score change with a batch size of one.
   - *Convolutional models.* The learning curves of all twelve runs: training loss and validation AUROC for each epoch.
   - *BUS-BRA.* The difference between the own-rule AUROC and the training report for each of the 18 evaluations.

   *Use in decisions.* The counter-class AUROC, the AUROC with both inputs, the realized shares, and the interval and Monte Carlo error of A(p) enter no decision rule. Four of the other values have a use that is already fixed: the maximum score change and the changed relations decide the batch check (4.7), the own-rule difference decides the check in 7.3, and the validation AUROC decides which epoch of a training is kept (3.4). Reporting them changes none of these rules.

   *Submitted version.* It gave only parts of these results: the counter-class AUROC of the opinion-fusion models, the expected label agreement at two values of p, a summary of the batch check, and the statement that the six BUS-BRA evaluations reproduced their own-rule AUROC.

## 11. Changes from the original protocols

| Change | Reason |
|---|---|
| Corrected labels | demonstrated error |
| K = 50 from the start in the fixed-model test | outcome of the original rule |
| One code version and environment for all retrained models | several original versions cannot be recovered |
| The results of the newly trained models take the place of the earlier results in the main tables | demonstrated errors in crops and labels. The earlier results stay in the supplement with their own original predictions, labelled as historical (9.4). A new training is not a recovery of an earlier run |
| Three mass pairs left out of the CC/MLO comparison, by a change in the pairing code (8.2) | no single label |
| Convolutional check and BUS-BRA replication, with its partner-only control: three seeds instead of one | comments of two reviewers. Both original protocols set seed 2026 only and excluded further seeds after the results were seen. The three seeds were fixed on 30 November 2026, when the original seed-2026 results were known, and are those of the earlier runs of this revision |
| Partial label matching covers MobileNetV3 at three seeds, 48 evaluations instead of 40 (4.7) | the same evaluations as in the cross-evaluation |
| Probe cases of the batch check drawn again (4.7) | the original draw used the old labels |
| The work stops if the labels saved with a standalone model differ from the corrected test labels (7.3) | no old mammography model may enter a corrected result |
| Every failed check of 7.3 stops the job until a review; originally only the fixed-model test did | no unattended continuation after a failed check; limits and reporting stay the same |
| Interval for D − D_S; 90% interval of D for the comparison in 7.5; combined Monte Carlo error of the change for the two reduced banks (originally only for the 44 banks) | reviewer request for uncertainty; 7.5 needs a defined decision; descriptive; no new scores |
| Scoring design: always eight items per model run; one score per image for partner-only and late averaging; narrow flagged reporting | original failed checks |
| Layout probes of the score-cache protocol not repeated | the scoring design has no short last run; the direct scores of the fixed maps test the same question with more scores |
| Fresh restart from the first epoch after an interruption whose records fit a power loss | unstable power supply |
| Results without the affected test images (4.6) | for three test images, our crop and the provider's lesion crop do not agree, and the reason is not known; found after the original results |

Later changes are listed as deviations, with date, reason, and whether corrected results were already known.

## 12. Conditions for freezing

1. The technical review has accepted this text. No field is open.
2. The first author has adopted the whole protocol, including the flagged-reporting rule in 7.5.
3. The freeze record gives the file name, the SHA-256, the date and both decisions. After that, this file is not edited. Every later change is a listed deviation (section 11).
