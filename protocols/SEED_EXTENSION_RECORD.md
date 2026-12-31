# Seeds added to two analyses after their protocols were frozen

*Written on 24 December 2026 for this package, after the runs. It has no original in the study's folders.*

**What the protocols said.** `CNN_CHECK_PROTOCOL.md`: "Seed 2026 only" and "no extra seeds chosen after inspection". `BUSBRA_PROTOCOL.md`: "One seed" and "No runs, seeds, folds or models are added or replaced after the results are seen".

**What was done.** During the revision of the paper, one reviewer asked for more runs, and another named the single seed as a weakness. Seeds 2027 and 2028 were added, and the seed-2026 runs were repeated. For this, 27 models were trained: 12 for the convolutional check, and 15 for the BUS-BRA replication (12 concatenation models and three ultrasound models).

**When.** The three seeds were fixed on 30 November 2026, when the original seed-2026 results were known. Four seed-2026 mass models were trained on 7 December 2026, together with other models with corrected crops. The other 23 models, with all added seeds, were trained in a later job that began on 10 December 2026.

**What stayed the same.** The recorded training settings, the test cases and the decision rules. The saved settings of each of the 27 models were compared with those of the original run of the same dataset and pairing rule: only the seed and the output folder differ. This does not show that the code, the computer or the library versions were the same.

**What also differed.** The crops of 78 mass images (57 training, 8 validation, 13 test) had been corrected before these runs. For the masses, a difference from the original seed-2026 results is therefore not an effect of the seed alone.

**Reporting.** Each seed is judged on its own, and the paper reports the results of every seed. The original seed-2026 results of the BUS-BRA replication are kept apart in its supplement, with a label.

**What this means.** The added runs depart from both protocols. They show how much the results vary between trainings. They add no patients, and they were not planned before the first results were known.
