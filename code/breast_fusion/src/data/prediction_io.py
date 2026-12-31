"""
Keyed export and import of per-image test predictions (shared by train_unimodal.py and the BUS-BRA readers).

With pandas 3, `Series.astype(str).values` can be an object array, which numpy saves as a pickled object array;
readers that keep the safe default allow_pickle=False then fail.
Every array is therefore written as a fixed-width unicode or numeric array, and the reader validates labels, scores, keys
and Cases (not the vacuity) before anything uses them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _key_column(df):
    return df["filename"] if "filename" in df else df["output_path"].map(lambda s: Path(s).name)


def export_test_predictions(path, test_df, y_true, y_score, vacuity=None):
    """Write y_true, y_score (and vacuity), key (file name) and, when the split has a Case column, case.
    Rows follow test_df order (unshuffled test loader). All string arrays are fixed-width unicode (no pickle)."""
    y_true = np.asarray(y_true)
    keys = np.asarray(_key_column(test_df).astype(str).tolist(), dtype=str)
    if not (len(keys) == len(y_true) == len(y_score)):
        raise ValueError("predictions and test split differ in length")
    if not np.array_equal(test_df["label"].to_numpy(), y_true):
        raise ValueError("labels differ from the test split order")
    arrays = {"y_true": y_true, "y_score": np.asarray(y_score, dtype=np.float64), "key": keys}
    if vacuity is not None:
        arrays["vacuity"] = np.asarray(vacuity, dtype=np.float64)
    if "Case" in test_df:
        arrays["case"] = np.asarray(test_df["Case"].astype(str).tolist(), dtype=str)
    for k, v in arrays.items():
        if v.dtype == object:
            raise TypeError(f"array {k} would be pickled")
    np.savez(path, **arrays)


def load_keyed_predictions(npz_path, split_df):
    """Load predictions written by export_test_predictions and validate them against the split rows they belong to.
    Checks: required arrays present and loadable without pickle; equal lengths; finite scores; unique keys; the same
    key set as the split; labels equal per key; Case equal per key when the split has a Case column.
    Returns a DataFrame with columns filename, y, score (and case), in split order."""
    z = np.load(npz_path)  # allow_pickle=False: object arrays raise here instead of being trusted
    required = ["y_true", "y_score", "key"] + (["case"] if "Case" in split_df else [])
    missing = [k for k in required if k not in z.files]
    if missing:
        raise ValueError(f"{npz_path}: missing arrays {missing}")
    arr = {k: z[k] for k in required}  # materializes every array (raises on pickled object arrays)
    n = len(arr["key"])
    if any(len(v) != n for v in arr.values()):
        raise ValueError(f"{npz_path}: arrays have different lengths")
    if not np.all(np.isfinite(arr["y_score"].astype(float))):
        raise ValueError(f"{npz_path}: non-finite scores")
    keys = arr["key"].astype(str)
    if len(set(keys)) != n:
        raise ValueError(f"{npz_path}: duplicate keys")
    split = split_df.assign(filename=_key_column(split_df).astype(str))
    if set(keys) != set(split["filename"]) or len(split) != n:
        raise ValueError(f"{npz_path}: keys do not match the split's images one to one")
    pred = pd.DataFrame({"filename": keys, "y": arr["y_true"].astype(int), "score": arr["y_score"].astype(float)})
    if "case" in arr:
        pred["case"] = arr["case"].astype(str)
    j = split.merge(pred, on="filename", how="left", validate="one_to_one")
    if not (j["label"].astype(int) == j["y"]).all():
        raise ValueError(f"{npz_path}: labels differ from the split for some keys")
    if "case" in pred and not (j["Case"].astype(str) == j["case"]).all():
        raise ValueError(f"{npz_path}: Case differs from the split for some keys")
    cols = ["filename", "y", "score"] + (["case"] if "case" in pred else [])
    return j[cols].reset_index(drop=True)
