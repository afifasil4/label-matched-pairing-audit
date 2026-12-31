# Paper 1 mask diagnostic: amendment v2 (4 Nov 2026), written AFTER the v1 outcome was read

**The v1 outcome stands and is reported: UNRESOLVED (method check 25 of 30, 27 required).** This amendment is not blind. It was written after reading v1's results, and it says so wherever it is reported.

## Why
In v1's output, the provider's ROI image matched at correlation 1.0000 in almost every entry, but many entries also showed a second peak of 1.0000. Correlation is unstable in flat image areas, where the denominator is near zero. So v1's rule "the best other peak must be at least 0.05 lower" rejected good matches, as a defect of the locator, not of the data. This caused 4 of the 5 control failures and all 28 unresolved affected masses.

## The only change: the validity test of the match
A match at native scale is **valid if the provider's ROI image equals the mammogram exactly, pixel for pixel, at the located position** (searched through the 50 lowest values of OpenCV's squared-difference map). This uses no threshold, and flat areas cannot produce it unless the ROI itself is constant. For entries with mismatched dimensions only, and only if there is no exact match, the once-rescaled search of v1 stays, on the correlation map with flat positions removed (local variance below 0.1% of the template's), with v1's thresholds (peak at least 0.90; other peak at least 0.05 lower), and is labeled approximate.

**Unchanged:** the entries and the seed; the identity, type and reproduction checks; U, S and the padded boxes; the 5-pixel locator tolerance; the mapping verdicts; the one-pixel boundary rule; the method check (27 of 30); the global outcome rule; `c` and its bins.

## Added, descriptive only and never a gate
`roi_share`: the share of the located provider ROI box that lies inside the crop the pipeline actually used. `roi_center_in_crop`: whether the ROI box's center lies inside that crop. `roi_vs_u`: ROI size over mask box size. These describe box geometry, not histological lesion truth.

## Limits
The provider's ROI location is evidence from the same dataset. If `neither` is common, no single mapping from mask to mammogram is established, and a simple rescale of the mask must not be presented as the fix. No qualified reader takes part. Outcome v2 is reported beside outcome v1, never instead of it.
