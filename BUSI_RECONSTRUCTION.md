# BUSI: how to build the inputs from your own copy

We do not redistribute BUSI or files derived from it, because we could not establish the terms of use of the data. These steps follow the study's method. The commands were taken from the scripts by reading. **They were not run from this package.**

**Get the data.** Download BUSI from its authors (Al-Dhabyani et al., Data in Brief, 2020) and follow their terms. The scripts expect the folder `code/breast_fusion/data/raw/BUSI/Dataset_BUSI_with_GT/` with the subfolders `benign` and `malignant`.

**Run from `code/breast_fusion/`:**

1. `python src/data/preprocess_busi.py --raw_dir data/raw/BUSI/Dataset_BUSI_with_GT --out_dir data/processed/busi --split_csv data/splits/busi_splits.csv --target_size 384 --seed 2026`
   This makes the crops and a first split by image. Expected: 647 images, 437 benign and 210 malignant. This first split is only an input of the next steps.
2. `python scripts/audit_busi_duplicates.py`
   This checks the published list of duplicate pairs (Pawłowska et al., 2023) on the pixels and searches for more.
3. Optional: `python scripts/make_busi_review_sheet.py`
   This makes a page on which you can judge the similar pairs yourself. Save your answers as `results/busi_duplicate_audit/busi_review_decisions.csv`. The page contains BUSI images, so do not share it. The next script uses the answers in this way:
   - **Two similar images with the same label** are linked and go into one group. The answer "Different lesions" removes only this direct link: if other images still connect the two, they stay in one group. The page says that you can leave a clearly different pair unanswered. This is right only for a pair of one benign and one malignant image.
   - **A group with both labels** is excluded unless you give its true label, benign or malignant. "Different lesions" in the questions about its pairs removes single links; the group is divided only if no other link connects its parts. The answer "These are not the same lesion" for the whole group has no effect: the group is still excluded.
   - **A group of exactly two images with both labels** can appear twice, as a group and as a pair. If you answer both, only the answer for the pair is used. To keep the group with one label, leave the pair unanswered.
4. `python scripts/make_busi_grouped_split.py`
   This makes the split by duplicate group and the normalization statistics. Without your answers, it uses the rules in its header.
5. Compare the printed counts with those in Section III-B of the paper.

**What to expect.** You will probably not get our exact split:

- The script numbers the duplicate groups from an unordered set. The numbers can change between runs unless the setting `PYTHONHASHSEED` is fixed, and the split can depend on them. We know this from reading the code; we did not test it.
- The version of scikit-learn that made our split was not recorded.
- Our split file and review file are withheld.

A model trained on another split is a new model, and its results can differ from those in the paper. Images in different groups can still come from the same woman, because BUSI provides no patient identifiers.
