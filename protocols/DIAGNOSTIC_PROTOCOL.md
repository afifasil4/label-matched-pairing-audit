# Paper 1: geometry diagnostic of the CBIS-DDSM ROI-mask dimension mismatches (protocol v1, 4 Nov 2026)

Written and frozen BEFORE any new output of this diagnostic was read. It is a prespecified follow-up to a known defect signal, not a blind test: the original box-overlap estimates are already known. It implements the
rule accepted on 13 Oct 2026 (DECISIONS 06:26 and 06:41), after the author's decision of 4 Nov 2026 to run the check first. Read-only on `breast_fusion/`. No training, no model, no prediction, no result file is opened. Labels are used
only to spread the control sample and are not shown in the overlays. Nothing here changes the manuscript. A correction, if any, needs a separate amendment and the author's decision.

## 1. Entries
- **Affected masses:** every entry of `data/splits/cbis_masses_splits.csv` whose mask array and mammogram differ in dimensions (expected 78, from the old audit), selected from DICOM headers.
- **Calcifications:** every such entry of `data/splits/cbis_calcs_splits.csv` (expected 2).
- **Controls:** 30 mass entries with equal dimensions, 10 per split (train, validation, test), drawn with `numpy.random.default_rng(2026)`: within a split, entries are shuffled and taken round-robin over (view, label) strata, so that both views and labels are covered where feasible. The draw uses only names, dimensions, view and label.

## 2. Per entry
1. **Identity and type.** The folder names from the split file. The mammogram and mask are chosen as the pipeline chooses: the largest pixel array over sorted DICOM paths. Record the selected paths, whether the old audit's file-size choice gives the same file, the DICOM dimensions, whether the selected mask holds at most two distinct values (binary), and the other DICOM in the mask folder, which is the provider's cropped ROI image (more than two distinct values). A mask that is not binary, or a missing ROI image, makes the entry **unresolved**.
2. **Exact reproduction.** Run the pipeline's own `process_single_pair` on the raw files and compare with the saved PNG, pixel by pixel. Record equal or not, and the pipeline's own padded crop box.
3. **Independent location.** Find the provider's ROI image in the full mammogram by normalized cross-correlation (OpenCV `TM_CCOEFF_NORMED`), without using the mask. Search at native scale. For entries with mismatched dimensions only, and only if native scale fails, search once more with the ROI image rescaled by the inverse dimension ratio; no other transform is tried. A match is **valid** if the peak correlation is at least 0.95 at native scale (at least 0.90 if rescaled) and the best peak away from it (outside a window of half the ROI size around the first) is at least 0.05 lower. Otherwise the entry is **unresolved**. T is the located box.
4. **Boxes.** U: the tight box of all nonzero mask pixels, in the mask's own coordinates, which the pipeline used directly. S: U scaled by the mammogram-to-mask dimension ratio per axis (the proportional mapping).
5. **Mapping verdict**, from centers of boxes, with a locator tolerance of 5 source pixels (the provider's crop need not be exactly tight to the mask):
   - `proportional`: T's center within 5 pixels of S's on both axes, and not within 5 pixels of U's;
   - `identity`: T's center within 5 pixels of U's on both axes, and not within 5 pixels of S's;
   - `both`: within 5 pixels of both (the lesion is too near the origin to separate them);
   - `neither`: within 5 pixels of neither;
   - `unresolved`: no valid match, or the checks of step 1 failed.
6. **Confirmed misalignment** (the 13 Oct rule): mapping `proportional`, and a boundary of the original padded crop differs from the correctly mapped padded crop (`pad_and_clip_bbox` applied to S rounded to integers) by more than **one source pixel**. The tolerance is an engineering convention, not a clinical standard. For `both`: confirmed only if that boundary test also fails, otherwise not confirmed. `neither` is reported as "coordinates wrong, mapping not established", for a qualified reader; it does not count as confirmed.
7. **Consequence**, descriptive only and never a gate: where the mapping is `proportional`, `c` = (mask pixels, resized to the mammogram by nearest neighbor, that fall inside the original padded crop) / (all such mask pixels). Bins: c = 0; 0 < c < 0.50; 0.50 <= c < 0.95; c >= 0.95. These are mask pixels, not histological lesion truth.
8. **Overlay.** The full mammogram, downsampled, with the original crop (red), the located provider ROI (green) and the mapped crop (blue dashed). No label or prediction is shown.

## 3. Global rule, fixed in advance
- **Method check:** at least 27 of the 30 controls have a valid match and mapping `identity` or `both`. If this fails, the supplied ROI images are not accepted as a locator, and the outcome is **UNRESOLVED**, whatever the affected entries show.
- **DEFECT CONFIRMED:** the method check passes and at least one affected mass entry is a confirmed misalignment. The count over all 78 gives its extent. Under the 13 Oct rule, a systematic mapping defect means correcting every affected input and repeating the dependent analyses, whether or not more than half lose most of the lesion and whether or not the AUROC changes. This is a recommendation for the author, who decides.
- **DEFECT NOT CONFIRMED:** the method check passes and all affected mass entries have mapping `identity`. Only this outcome would allow the words "potential crop-alignment error" to be removed.
- **UNRESOLVED:** anything else. The warning stays, and no simple rescale fix is launched.
- The calcification entries are reported separately and do not change the outcome for masses. A small dimension ratio alone does not prove they are harmless.

## 4. Limits, stated in advance
No qualified reader takes part, so `neither` and `unresolved` entries stay open. The provider's ROI image is evidence about location from the same dataset; it is not histological truth. Correlation thresholds and the 5-pixel locator tolerance are engineering choices made here, before any output was seen. Overlays are not blinded to file names.

## 5. Outputs
`results/entries.csv`, `results/summary.json`, `results/REPORT.md`, `results/overlays/`, in this folder. They are not part of the Overleaf package.
