# Paper 1 mask diagnostic: amendment v3 (4 Nov 2026), the LAST attempt; written AFTER v1 and v2 were read

**Outcomes so far, both reported and both standing: v1 UNRESOLVED (method check 25 of 30); v2 UNRESOLVED (method check 0 of 30).**

v2 assumed that the provider's ROI image equals the mammogram exactly. No control did, so that assumption was wrong: a correlation of 1.0000 means a perfect straight-line relation between pixel values, with a different brightness scale, not equal pixels. This was the amendment author's error, and the controls caught it.

## The only change from v1: flat positions are removed from the correlation map
At native scale, the match is the peak of OpenCV's `TM_CCOEFF_NORMED` map after removing positions whose local variance is below 0.1% of the template's (this is v2's rule for the rescaled search). **v1's thresholds are unchanged:** peak at least 0.95 at native scale, at least 0.90 if rescaled, and the best other peak at least 0.05 lower. The rescaled search runs only for entries with mismatched dimensions, and only if the native search fails. All other rules are v1's: the entries and seed, U, S, the padded boxes, the 5-pixel locator tolerance, the mapping verdicts, the one-pixel boundary rule, the method check (27 of 30), the global outcome rule. The descriptive fields of v2 stay, and two are added: the slope and intercept of the straight line relating ROI pixels to mammogram pixels at the located position.

## Stopping rule, fixed now
This is the last attempt. **If the method check fails again, the diagnostic ends at UNRESOLVED**, and any further step needs a qualified reader or a separate decision by the author. No threshold or tolerance is changed to obtain a result.

## Limits
Not blind: written after v1 and v2 were read, and reported beside them, never instead of them. The provider's ROI location is evidence from the same dataset. `neither` means that no simple mask-to-mammogram mapping is established.
