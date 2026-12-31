"""
Round-trip tests for src/data/prediction_io.py: the exporter used by train_unimodal.py and the keyed loader used by
scripts/busbra_us_competence.py and scripts/eval_leakage_control.py (CPU only, temporary files).

With pandas 3, a Case column (the patient identifier of BUS-BRA) taken as `Series.astype(str).values` can be an object
array, and a file that holds one cannot be read with allow_pickle=False. The tests check that the exporter never writes
such an array and that the loader rejects files that contain one. All records are made up.

Usage (from code/breast_fusion/):  python tests/test_prediction_io.py
Prints PASS or FAIL for each check, then "<n>/<n> passed"; exit code 0 only if every check passes.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.prediction_io import export_test_predictions, load_keyed_predictions  # noqa: E402

results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


def raises(fn):
    try:
        fn()
        return False
    except Exception:
        return True


def split(n=12):
    rng = np.random.default_rng(3)
    return pd.DataFrame({"filename": [f"bus_{i:04d}-l.png" for i in range(n)],
                         "Case": [i // 2 + 1 for i in range(n)],  # integers, like bus_data.csv
                         "label": rng.integers(0, 2, n)})


def main():
    d = Path(tempfile.mkdtemp())
    df = split()
    y, s, v = df["label"].to_numpy(), np.linspace(0.05, 0.95, len(df)), np.full(len(df), 0.3)

    f = d / "ok.npz"
    export_test_predictions(f, df, y, s, v)
    z = np.load(f)
    check("exporter writes no object arrays", all(z[k].dtype != object for k in z.files))
    out = load_keyed_predictions(f, df)
    check("round trip: keys, labels, Case and scores preserved",
          list(out["filename"]) == list(df["filename"]) and np.allclose(out["score"], s)
          and list(out["case"]) == [str(c) for c in df["Case"]])

    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    out2 = load_keyed_predictions(f, shuffled)
    check("permuted split rows align by key (harmless permutation)",
          list(out2["filename"]) == list(shuffled["filename"])
          and np.allclose(out2["score"], out.set_index("filename").loc[shuffled["filename"], "score"]))

    bug = d / "bug.npz"  # a file with an object-dtype Case array, which the exporter must never write
    np.savez(bug, y_true=y, y_score=s, key=np.asarray(df["filename"].tolist(), dtype=str),
             case=np.array([str(c) for c in df["Case"]], dtype=object))
    check("object-dtype Case array is rejected (allow_pickle=False)", raises(lambda: load_keyed_predictions(bug, df)))

    def variant(name, **over):
        arrays = {"y_true": y, "y_score": s.copy(), "key": np.asarray(df["filename"].tolist(), dtype=str),
                  "case": np.asarray([str(c) for c in df["Case"]], dtype=str)}
        arrays.update(over)
        arrays = {k: val for k, val in arrays.items() if val is not None}
        p = d / f"{name}.npz"
        np.savez(p, **arrays)
        return p

    check("missing case array rejected", raises(lambda: load_keyed_predictions(variant("nocase", case=None), df)))
    bad_s = s.copy(); bad_s[3] = np.nan
    check("non-finite score rejected", raises(lambda: load_keyed_predictions(variant("nan", y_score=bad_s), df)))
    dup = np.asarray(df["filename"].tolist(), dtype=str); dup[1] = dup[0]
    check("duplicate key rejected", raises(lambda: load_keyed_predictions(variant("dup", key=dup), df)))
    other = np.asarray(df["filename"].tolist(), dtype=str); other[5] = "bus_9999-l.png"
    check("unknown key rejected", raises(lambda: load_keyed_predictions(variant("unknown", key=other), df)))
    flip = y.copy(); flip[2] = 1 - flip[2]
    check("label mismatch rejected", raises(lambda: load_keyed_predictions(variant("label", y_true=flip), df)))
    cs = np.asarray([str(c) for c in df["Case"]], dtype=str); cs[4] = "999"
    check("Case mismatch rejected", raises(lambda: load_keyed_predictions(variant("case", case=cs), df)))
    check("length mismatch rejected", raises(lambda: load_keyed_predictions(variant("len", y_score=s[:-1]), df)))
    check("exporter refuses labels out of split order",
          raises(lambda: export_test_predictions(d / "x.npz", df, y[::-1], s, v)))

    n_fail = sum(1 for _, ok in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
