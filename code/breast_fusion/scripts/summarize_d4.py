"""Print a one-line summary per run of the fixed-model re-pairing test D4 (results/d4/*_K50/summary.json).

Usage (from breast_fusion/):
    python scripts/summarize_d4.py
"""

import glob
import json
from pathlib import Path


def verdict(v):
    if v["material_inflation_lower95_above_margin"]:
        return "material inflation"
    if v["inflation_CI95_above_0"]:
        return "inflation"
    if v["no_material_inflation_CI90_within_margin"]:
        return "no material inflation"
    return "inconclusive"


print(f"{'run':20s} {'A_L':>6} {'A_R':>6} {'A_M':>6} {'D':>6}  {'D 95% CI':>15}  {'counter':>7} {'absent':>6}  "
      f"verdict")
for p in sorted(glob.glob("results/d4/*_K50/summary.json")):
    s = json.load(open(p))
    o = s["auroc_other_conditions"]
    print(f"{Path(p).parent.name:20s} {s['A_L']:6.3f} {s['A_R']:6.3f} {s['A_M']:6.3f} {s['D']:6.3f}  "
          f"[{s['D_CI95'][0]:.3f},{s['D_CI95'][1]:.3f}]  {o['C']:7.3f} {o['N']:6.3f}  {verdict(s['verdict'])}")

# Every protocol check, including the ones that failed (see Paper1/D4_DEVIATIONS.md).
print(f"\n{'run':20s} {'fused prov':>10} {'invariant':>9} {'uni scores':>10} {'uni max|d|':>10} "
      f"{'uni AUROC d':>11} {'uni corr':>9} {'MCSE':>7} {'MCSE ok':>7}")
for p in sorted(glob.glob("results/d4/*_K50/summary.json")):
    s = json.load(open(p))
    c = s["checks"]
    print(f"{Path(p).parent.name:20s} {str(c['A_L_reproduces_training_report']):>10} "
          f"{str(c['disconnected_paths_invariant']):>9} {str(c['unimodal_reproduces_saved']):>10} "
          f"{c['unimodal_max_abs_diff_vs_saved']:10.4f} {c.get('unimodal_auroc_minus_saved', float('nan')):11.6f} "
          f"{c.get('unimodal_score_corr_vs_saved', float('nan')):9.5f} {s['A_R_mc_se']:7.4f} "
          f"{str(s['A_R_mc_se_within_limit']):>7}")
