"""Print a one-line summary per cross-evaluation run (results/crosspair/*/summary.json).

Usage (from breast_fusion/):
    python scripts/summarize_crosspair.py
"""

import glob
import json


def verdict(v):
    if v["material_inflation_lower95_above_margin"]:
        return "material inflation"
    if v["inflation_CI95_above_0"] and v["no_material_inflation_CI90_within_margin"]:
        return "detectable but below the 0.02 margin"
    if v["inflation_CI95_above_0"]:
        return "inflation"
    if v["no_material_inflation_CI90_within_margin"]:
        return "no material inflation"
    return "inconclusive"


rows = [json.load(open(p)) for p in glob.glob("results/crosspair/*/summary.json")]
rows.sort(key=lambda s: (s["model"], s["mammo"], s["train_rule"], s["seed"]))
print(f"{'model':11s} {'task':11s} {'trained':8s} {'seed':4s}  {'own':>5} {'A_L':>5} {'A_R':>5} {'A_M':>5} "
      f"{'D':>6}  {'D 95% CI':>15}  {'prov':4s}  verdict")
for s in rows:
    print(f"{s['model']:11s} {s['mammo']:11s} {s['train_rule']:8s} {s['seed']:4d}  {s['A_own']:5.3f} {s['A_L']:5.3f} "
          f"{s['A_R']:5.3f} {s['A_M']:5.3f} {s['D']:6.3f}  [{s['D_CI95'][0]:6.3f},{s['D_CI95'][1]:6.3f}]  "
          f"{'ok' if s['checks']['own_rule_reproduces_training_report'] else 'DIFF':4s}  {verdict(s['verdict'])}")
