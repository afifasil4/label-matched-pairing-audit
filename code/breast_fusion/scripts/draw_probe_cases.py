"""Draws the probe cases of the batch check of partial label matching (O2; protocol of the corrected analyses, section 4.7).

For each task, one random generator draws first 16 benign and then 16 malignant test images; the 32 are sorted by their place
in the test table. The rule is that of the original list, which was drawn from the original labels (SHA-256 in
ORIGINAL_SHA256): from the original tables, probe_list must return that list byte for byte. The list records the NumPy version.

No command line: call probe_list and write the bytes to Paper1/generated/o2_probe_cases.json, which
scripts/check_batch_independence.py reads (REPRODUCIBILITY.md, section 3, step 7).
"""
import json
from pathlib import Path

import numpy as np

ORIGINAL_SHA256 = "B4E481C5AD1BC382F106A790AA0B459538351D8B4FE6E8E3D67814CE2EBD7AD4"
TASKS = ("cbis_calcs", "cbis_masses")   # the place in this list is the task number t of the random seed
RULE = ("per task t (0=cbis_calcs, 1=cbis_masses): np.random.default_rng([20261009, 99, t]).choice(class indices, 16, "
        "replace=False), benign then malignant; sorted by case index")


def probe_list(build_dataset, data_root):
    """The list as bytes, drawn from the test tables under DATA_ROOT. BUILD_DATASET is the study's own loader."""
    out = {"rule": RULE, "numpy": np.__version__, "tasks": {}}
    for t, task in enumerate(TASKS):
        ds = build_dataset(task, "test", data_root)
        y = ds.labels.astype(int)
        rng = np.random.default_rng([20261009, 99, t])
        cases = sorted(int(i) for c in (0, 1) for i in rng.choice(np.where(y == c)[0], 16, replace=False))
        files = ds.df["output_path"].map(lambda s: Path(s).name).values
        patients = ds.df["patient_id"].values
        out["tasks"][task] = [{"case": i, "mammo_file": str(files[i]), "patient_id": str(patients[i]), "label": int(y[i])}
                              for i in cases]
    return json.dumps(out, indent=2).replace("\n", "\r\n").encode("ascii")   # the line ends of the original file
