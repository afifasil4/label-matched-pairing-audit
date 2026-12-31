# Cross-evaluation protocol for the retraining control (frozen 2026-10-07, before any run)

Claim-ledger item B4, with the internal reviewer's round-3 item D3 and round-4 schedule. This applies the D4 machinery
(`Paper1/D4_PROTOCOL.md`) to the benchmark baselines, so that training effects and evaluation effects can be
separated.

## Models
- **Trained models:** concat and trusted multi-view (`train_baselines.py`). Each is trained under two rules:
  class-aligned (`aligned`) and label-independent (`--random_us`, `random`).
- **Training setup:** calcifications and masses, seeds 2026–2028, `busi_grouped` ultrasound, July hyperparameters,
  **batch size 8 for both rules**. July used 4 for aligned and 8 for random; that confound is removed.
- **Late averaging:** no training. It averages the standalone CBIS model (`checkpoints/unimodal_s<seed>`) and the
  new BUSI model (`checkpoints/p1r_unimodal_s<seed>/busi_grouped`). The same models are used under both rules; in
  July, aligned late averaging used the April models, which was a confound.

## Evaluation (every fitted model, whatever its training rule)
- **L:** label-matched test pairs, `PseudoPairDataset(split="test", seed, pair_mode="aligned")`.
- **R_k, k = 1..50:** label-independent partners, `RandomState(1000 + k)`. These are the same maps as in D4.
- **C:** counter-class partners, `RandomState(999)`. Diagnostic only.
- **Own-rule provenance:** the model's own training-time test pairs must reproduce the AUROC reported by
  `train_baselines.py` to within 1e-6. As in D4 deviation 1, bfloat16 non-determinism is reported if it occurs.
- **A_M:** the standalone CBIS model of the same seed. The same function is used as in D4.

## Estimands and inference
- A_L, A_R (mean over k of AUROC), D = A_L − A_R, A_M, and A_R − A_M, for each fitted model.
- Patient-cluster bootstrap: 5,000 replicates, `default_rng(20261007)`, the same resample for all conditions.
  Percentile 95% and 90% intervals.
- Monte Carlo error of A_R is reported. K = 50 is fixed in advance, from D4 deviation 2.
- The D4 decision rules apply to D for each fitted model (±0.02 audit margin).

## Pre-stated expectations (stated so they can be checked, not rules)
- **Aligned-trained models:** D is materially above 0.
- **Random-trained models:** D lies within ±0.02. Their partner carries no label information in training.
- **Late averaging:** D is materially above 0, because the ultrasound model scores its own image.

## Disk handling
Free disk is about 8.6 GB. Each trained model is cross-evaluated immediately after training, then its
`best_model.pt` is deleted. Predictions and summaries are kept.

---

## Amendment 1 (2026-10-08, after the internal reviewer's round 6; the frozen text above is left unchanged)

- **Archiving.** From 2026-10-08 13:13, checkpoints are kept, not deleted, for archiving. Twelve runs completed
  earlier have no weights; they are listed in `Paper1/CLAIM_LEDGER.md` ("Checkpoint archiving"). Their predictions,
  per-condition scores, pairing maps, logs and seeds are kept.
- **Release.** The release will distinguish metric recomputation, which is possible for all runs, from re-running
  the original model, which is not possible for those twelve. Any retraining would be a new replication, never the
  source of the reported predictions.
- **Provenance tolerance.** The own-rule provenance check was exact (difference 0.0) in every run so far. The
  bfloat16 caveat above has not been needed.

## Amendment 2 (2026-10-08 22:25, after the internal reviewer's review at 21:57; the text above is left unchanged)

- **Correction to Amendment 1.** Amendment 1 says pairing maps are kept. For the first 24 cross-evaluations this is
  not accurate: the evaluator saved per-case scores, labels and patient IDs, but not the partner image used for each
  case under each condition. Those maps are fully determined by the frozen manifests, the seeds and the code
  (`PseudoPairDataset` for own/L, `RandomState(1000 + k)` for R_k, `RandomState(999)` for C), so they can be
  regenerated without running any model. Any such file will be labelled "reconstructed", not original.
- **Archiving from now on.** `scripts/eval_crosspair.py` now writes `pairing_maps.csv` (mammogram file, patient ID,
  label and the ultrasound file for own, L, C and R1..R50) next to `predictions_wide.csv`, and writes `summary.json`
  last, atomically, as the completion marker. Runs evaluated this way record `pairing_maps_archived_at_run_time: true`
  in their summary; earlier summaries lack this field.
- **No change to estimands, rules, K or margins.** The Monte Carlo error of A_R exceeds 0.002 in all aligned-trained
  and late-averaging runs (about 0.003 to 0.005) and is below it in all random-trained runs; K stays at 50 as fixed
  above, and the MC errors are reported.
