"""The format of the stored scores ("cache"), its checks and its lookups (score-cache protocol, sections 2, 3 and 5), for
the analyses behind Supplementary Tables S24 to S29.

Imported by scores_a.py, which writes tables in this format and uses MODES, Expect and validate. This module only reads.
load, Cache, late_avg and partner_only are the reader of the first job of these analyses, on the original labels.
For the corrected labels, s7_first.py and s7_second.py look the scores up with their own code.

One cache is the scores of one model output ("mode"): one float32 .npy array (C order, little-endian) and one metadata
JSON, both identified by their SHA-256. Kinds, by mode (protocol section 2):
- "pair": shape (n rows, B donors); cell (r, d) is the score of row r with global donor d (flat position r x B + d);
- "row": shape (n,), a per-row vector that does not depend on the partner (standalone_m, fv2_absent);
- "row_matched": shape (n,), fv2_bypass scored per row with its matched donor, the donors recorded in the metadata;
- "bank": shape (B,), standalone_u per bank image.
late_avg and partner_only are never cached: they are composed from the per-image caches by lookup (protocol section 2).

A cache is refused, never repaired: no clipping, filling, wrapping, re-indexing or recomputation (protocol sections 5 and 7).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "s1_cache_v1"
# mode: (kind, exact call, score), as in protocol section 2. The metadata must carry the same call and score text.
MODES = {
    "fused_evid": ("pair", "evid_f, evid_m, evid_u, extras = model(x_m, x_u)", 'evid_f["probs"][:, 1]'),
    "fused_softmax": ("pair", "logits = model(x_m, x_u)", "softmax(logits.float(), dim=1)[:, 1]"),
    "fv2_both": ("pair", 'model(x_m, x_u, regime="both"), return item 0', 'item0["probs"][:, 1]'),
    "fv2_nominal_mammo": ("pair", 'model(x_m, x_u, regime="mammo", bypass_xattn=False), return item 0',
                          'item0["probs"][:, 1]'),
    "fv2_absent": ("row", 'model(x_m, None, regime="mammo"), return item 0', 'item0["probs"][:, 1]'),
    "fv2_bypass": ("row_matched", 'model(x_m, x_u, regime="mammo", bypass_xattn=True), return item 0',
                   'item0["probs"][:, 1]'),
    "standalone_m": ("row", "evid, _ = model(x_m)", 'evid["probs"][:, 1]'),
    "standalone_u": ("bank", "evid, _ = model(x_u)", 'evid["probs"][:, 1]'),
}
# Scoring era and computation path of every S1 cache (protocol section 0): separate fields from the training era, with
# fixed values, so that no cache from another path passes as S1. scores_a.py replaces the path by the name of its layout.
SCORING_ERA = "revision"
COMPUTATION_PATH = "S1"
# Identity fields are compared exactly with the expected values (a field may be expected None, e.g. the task of a bank
# cache). The other REQUIRED fields must be present and, except the row and donor keys, not empty. Of these, validate()
# compares only the layout, the keys, the shape and the dtype with what is expected.
IDENTITY = ("format", "mode", "call", "score", "kind", "task", "bank", "family", "training_rule", "seed",
            "training_era", "scoring_era", "computation_path", "checkpoint_sha256")
REQUIRED = IDENTITY + ("checkpoint_path", "constructor_config", "code_sha256", "dependency_versions",
                       "transform_sha256", "normalization_sha256", "settings_readback", "image_sha256", "layout",
                       "row_keys", "donor_keys", "array_sha256", "shape", "dtype")
NONEMPTY = tuple(f for f in REQUIRED if f not in IDENTITY + ("row_keys", "donor_keys"))
# Protocol section 4: pair caches in row-major order over the flattened (rows x donors) sequence; per-image and per-row
# vectors in test order; batch size 8, the last batch short, no shuffling. For the corrected labels the last batch is
# filled to 8 (S4 protocol, 7.1), and scores_a.expected replaces "last_batch".
LAYOUT_PAIR = {"order": "C", "cell": "r * B + d", "batch_size": 8, "last_batch": "short", "shuffle": False}
LAYOUT_VECTOR = {"order": "C", "cell": "test order", "batch_size": 8, "last_batch": "short", "shuffle": False}


class CacheError(Exception):
    pass


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


class Expect:
    """What one cache must be, given by the caller and never taken from the cache itself.
    row_keys: [[row ID, file, label, patient ID]] or None for a bank cache; donor_keys: [[donor ID, file, label]] or
    None for a row cache; matched_donors: the fv2_bypass donors (global IDs, one per row) or None."""

    def __init__(self, mode, task, bank, family, training_rule, seed, training_era, checkpoint_sha256,
                 row_keys, donor_keys, matched_donors=None):
        if mode not in MODES:
            raise CacheError(f"unknown mode {mode}")
        self.kind, self.call, self.score = MODES[mode]
        self.identity = {"format": FORMAT, "mode": mode, "call": self.call, "score": self.score, "kind": self.kind,
                         "task": task, "bank": bank, "family": family, "training_rule": training_rule, "seed": seed,
                         "training_era": training_era, "scoring_era": SCORING_ERA,
                         "computation_path": COMPUTATION_PATH, "checkpoint_sha256": checkpoint_sha256}
        self.row_keys, self.donor_keys = row_keys, donor_keys
        if matched_donors is not None:
            md = np.asarray(matched_donors)
            if md.ndim != 1 or not np.issubdtype(md.dtype, np.integer):
                raise CacheError("matched donors must be a 1-D integer array")
            matched_donors = [int(v) for v in md]
        self.matched_donors = matched_donors
        if self.kind in ("pair", "row", "row_matched") and not row_keys:
            raise CacheError("row keys required")
        if self.kind in ("pair", "bank", "row_matched") and not donor_keys:
            raise CacheError("donor keys required")
        if self.kind == "row" and donor_keys is not None:
            raise CacheError("a partner-independent row cache has no donor keys")
        if self.kind == "bank" and row_keys is not None:
            raise CacheError("a bank cache has no row keys")
        if (self.kind == "row_matched") != (matched_donors is not None):
            raise CacheError("matched donors go with fv2_bypass only")
        if matched_donors is not None and (len(matched_donors) != len(row_keys)
                                           or min(matched_donors) < 0 or max(matched_donors) >= len(donor_keys)):
            raise CacheError("matched donors must be one global donor ID per row")
        self.layout = LAYOUT_PAIR if self.kind == "pair" else LAYOUT_VECTOR

    def shape(self):
        n = len(self.row_keys) if self.row_keys else None
        B = len(self.donor_keys) if self.donor_keys else None
        return {"pair": (n, B), "row": (n,), "row_matched": (n,), "bank": (B,)}[self.kind]


def _canon(x):
    """Canonical JSON text: compares whole values, types included (1 and true, 1 and "1", 1 and 1.0 differ)."""
    return json.dumps(x, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _keys_ok(keys, width, what):
    if not isinstance(keys, list) or any(not isinstance(k, list) or len(k) != width for k in keys):
        raise CacheError(f"{what} keys malformed")
    ids = [k[0] for k in keys]
    if ids != list(range(len(keys))):
        raise CacheError(f"{what} IDs are not 0..{len(keys) - 1} in order")
    if len({k[1] for k in keys}) != len(keys):
        raise CacheError(f"duplicate {what} file")


def validate(arr, meta, expect):
    """The checks of protocol section 3, before any lookup: identity, keys, exact shape and axis order, dtype float32,
    every score finite and within 0 to 1. Raises CacheError on the first failure."""
    if not isinstance(meta, dict):
        raise CacheError("metadata is not an object")
    missing = [f for f in REQUIRED if f not in meta]
    empty = [f for f in NONEMPTY if f in meta and meta[f] in (None, "", [], {})]
    if missing or empty:
        raise CacheError(f"metadata fields missing {missing} or empty {empty}")
    for f, want in expect.identity.items():
        if _canon(meta[f]) != _canon(want):
            raise CacheError(f"identity field {f}: {meta[f]!r}, expected {want!r}")
    if _canon(meta["layout"]) != _canon(expect.layout):
        raise CacheError(f"layout {meta['layout']!r}, expected {expect.layout!r}")
    if expect.row_keys is not None:
        _keys_ok(meta["row_keys"], 4, "row")
        if _canon(meta["row_keys"]) != _canon(expect.row_keys):
            raise CacheError("row keys differ from the bound rows (order, file, label or patient)")
    elif meta["row_keys"] is not None:
        raise CacheError("a bank cache carries no row keys")
    if expect.donor_keys is not None:
        _keys_ok(meta["donor_keys"], 3, "donor")
        if _canon(meta["donor_keys"]) != _canon(expect.donor_keys):
            raise CacheError("donor keys differ from the bound bank (order, file or label)")
    elif meta["donor_keys"] is not None:
        raise CacheError("a row cache carries no donor keys")
    if expect.kind == "row_matched":
        if _canon(meta.get("matched_donors")) != _canon(expect.matched_donors):
            raise CacheError("matched donors differ from the binding")
    elif "matched_donors" in meta:
        raise CacheError("matched donors belong to fv2_bypass only")
    want_shape = expect.shape()
    if not isinstance(arr, np.ndarray) or arr.dtype != np.dtype("<f4"):
        raise CacheError(f"dtype {getattr(arr, 'dtype', None)}, expected little-endian float32")
    if arr.shape != want_shape or list(arr.shape) != list(meta["shape"]) or meta["dtype"] != "<f4":
        raise CacheError(f"shape {arr.shape} (metadata {meta['shape']}), expected {want_shape}")
    if not arr.flags["C_CONTIGUOUS"]:
        raise CacheError("array is not in C order")
    if not np.isfinite(arr).all():
        raise CacheError("non-finite score")
    if (arr < 0).any() or (arr > 1).any():
        raise CacheError("score outside 0 to 1")


def load(npy_path, meta_path, expect, npy_sha256, meta_sha256):
    """Load one cache after comparing the SHA-256 of its two files with the given values, then validate it."""
    for p, want in ((npy_path, npy_sha256), (meta_path, meta_sha256)):
        got = sha256_file(p)
        if got != want.upper():
            raise CacheError(f"{Path(p).name}: SHA-256 {got}, expected {want}")
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    if meta.get("array_sha256", "").upper() != npy_sha256.upper():
        raise CacheError("metadata does not name the array it describes")
    with open(npy_path, "rb") as fh:
        arr = np.load(fh, allow_pickle=False)
    validate(arr, meta, expect)
    return Cache(arr, meta, expect)


def _ids(x, size, what):
    x = np.asarray(x)
    if x.ndim != 1 or not np.issubdtype(x.dtype, np.integer):
        raise CacheError(f"{what} IDs must be a 1-D integer array")
    if x.size and (x.min() < 0 or x.max() >= size):
        raise CacheError(f"{what} ID out of range 0..{size - 1}")
    return x.astype(np.int64)


def _allowed(allowed, B):
    a = _ids(allowed, B, "allowed")
    if a.size == 0 or not np.array_equal(a, np.unique(a)):
        raise CacheError("allowed IDs must be non-empty, sorted and unique")
    return a


class Cache:
    """A validated cache. Lookups refuse out-of-range, missing or excluded IDs; they never clip, fill or wrap."""

    def __init__(self, arr, meta, expect):
        self.arr, self.meta, self.expect = arr, meta, expect
        self.kind = expect.kind
        self.arr.setflags(write=False)

    def pair(self, rows, donors, allowed):
        """Scores of rows[i] with global donor donors[i]; every donor must be in the allowed IDs."""
        if self.kind != "pair":
            raise CacheError(f"pair lookup on a {self.kind} cache")
        n, B = self.arr.shape
        rows, donors = _ids(rows, n, "row"), _ids(donors, B, "donor")
        if rows.shape != donors.shape:
            raise CacheError("rows and donors differ in length")
        if not np.isin(donors, _allowed(allowed, B)).all():
            raise CacheError("excluded donor requested")
        return self.arr[rows, donors]

    def map_scores(self, donor_map, allowed):
        """Every row (in row order) with its donor under one map: cache[rows, map]."""
        return self.pair(np.arange(self.arr.shape[0]), donor_map, allowed)

    def row_vector(self):
        """A partner-independent per-row vector (row) or the matched-donor bypass vector (row_matched)."""
        if self.kind not in ("row", "row_matched"):
            raise CacheError(f"row vector of a {self.kind} cache")
        return self.arr

    def bank_scores(self, donors, allowed):
        """Per-image ultrasound scores of the given global donors."""
        if self.kind != "bank":
            raise CacheError(f"bank lookup on a {self.kind} cache")
        B = self.arr.shape[0]
        donors = _ids(donors, B, "donor")
        if not np.isin(donors, _allowed(allowed, B)).all():
            raise CacheError("excluded donor requested")
        return self.arr[donors]


def late_avg(pm, pu, donor_map, allowed):
    """late_avg: (p_m + p_u) / 2 in float32 from the per-image caches (protocol section 2)."""
    if pm.expect.identity["mode"] != "standalone_m" or pu.expect.identity["mode"] != "standalone_u":
        raise CacheError("late averaging composes standalone_m with standalone_u")
    p_m = pm.row_vector()
    p_u = pu.bank_scores(donor_map, allowed)
    if p_m.shape != p_u.shape:
        raise CacheError("map length differs from the rows")
    return (p_m + p_u) / np.float32(2)


def partner_only(pu, donor_map, allowed):
    """partner_only: the independent ultrasound model's score of the selected donor (protocol section 2)."""
    if pu.expect.identity["mode"] != "standalone_u":
        raise CacheError("partner-only reads a standalone_u cache")
    return pu.bank_scores(donor_map, allowed)
