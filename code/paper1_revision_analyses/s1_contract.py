"""Names, file layouts and checks shared by the programs of the first stored-score job (S1), which made the analyses with
500 re-pairings on the original labels.

For the corrected labels (Supplementary Tables S24 to S29), scores_a.py uses only sha256_bytes, transform_sha256 and
write_exclusive of this file, and s1_common.py uses transform_record, the names of the files and markers, and the exit
codes. The rest describes what the programs of the first job wrote and read. Those programs are not in this package:
s1_preflight, s1_score, s1_vcheck, s1_dry, s1_job_checks and queue_validators (scoring and its checks), s1_bind,
s1_bind_gen and s1_evidence (reading and judging the scores), s1_resolve, s1_driver and s1_artifacts (statistics).
Needs only the standard library. It reads or writes a file only in read_list and write_exclusive.

Terms
- cache: the stored scores of one model output (s1_cache.py). A cache step scores one cache.
- V1 to V5: the checks of section 8 of the score-cache protocol. V1: direct scores in the order of a map; V2: other
  places in a batch; V3: the bypass path; V4: repeat with the same batches; V5: late averaging and partner-only. A V-step
  scores the samples of V1 to V4 for one cache, a V5 step those of V5 for one task and ultrasound bank.
- journal: one line per batch of a step. marker: the outcome record of a step.
- binding: S1_BINDING.json, which lists every model, input file and step of the job with its SHA-256.
- map archive: the files with all partner lists. MAP_REF: the reference to one map in it.
- O2, O5, O9, O10, O11: numbers of results. O2 is the comparison with the scores of earlier evaluations, under the
  label-matched map and the first 50 re-pairings; s6_sets.py explains O3 to O11. Other folders of this package use "O2"
  and "O3" for other analyses.
- D19 (in two texts below): the rule that a scoring step imports study code only from files listed in the binding.
"""
import hashlib
import json
import os
import re

# Outcomes of a step.
# REFUSED: settings, a hash, identity, keys, layout, an unlisted file, an unbound import or a write error.
# FAILED: a Python or CUDA error, OOM, or a strict-load mismatch (journal and .part kept; marker FAILED; exit 0).
# SKIPPED: a V-step whose cache FAILED. A V5 step and the preflight are never SKIPPED; a preflight is never FAILED
# (any preflight problem is REFUSED, because every later step depends on it).
COMPLETE, FAILED, SKIPPED, REFUSED = "COMPLETE", "FAILED", "SKIPPED", "REFUSED"
MARKER_OUTCOMES = (COMPLETE, FAILED, SKIPPED)      # written as the step's declared marker, exit 0
EXIT_OK, EXIT_REFUSED = 0, 2                       # REFUSED: non-zero exit, the job stops; a crash is any other code

KINDS = ("preflight", "cache", "vstep", "v5")
N_STEPS = 175                                      # 1 preflight + 85 cache steps + 85 V-steps + 4 V5 steps
OUT = "s1"                                         # every job file is under <root>/s1/
SUBDIR = {"preflight": "s1/preflight", "cache": "s1/caches", "vstep": "s1/vchecks", "v5": "s1/v5"}
MAX_NAME = 200                                     # Windows-valid names under 200 characters
_SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")


def part(x):
    """One stem component: None is written 'none'; only [A-Za-z0-9_.-] is allowed, because the names of the results hold
    '|', which a file name cannot."""
    s = "none" if x is None else str(x)
    if not _SAFE.match(s):
        raise ValueError(f"not a safe name component: {s!r}")
    return s


def cache_stem(n, task, bank, family, rule, seed, mode):
    """C{nnn}_{task}_{bank}_{family}_{rule}_{seed}_{mode}; n is the step's 1-based position among cache steps."""
    s = f"C{n:03d}_" + "_".join(part(x) for x in (task, bank, family, rule, seed, mode))
    if len(s) >= MAX_NAME:
        raise ValueError(f"stem too long: {s}")
    return s


def vstep_stem(cstem):
    """A V-step's stem: its cache's stem with the leading C replaced by V (one V-step per cache)."""
    if not cstem.startswith("C"):
        raise ValueError(f"not a cache stem: {cstem}")
    return "V" + cstem[1:]


def v5_stem(task, bank):
    return f"V5_{part(task)}_{part(bank)}"


PREFLIGHT_STEM = "P000_preflight"
# The preflight is the first step: it compares every input with its SHA-256 before anything is scored. Its record
# <stem>.json has exactly the keys below. rehashed: how many files were compared in each group ("checkpoint",
# "constructor source", "images", "splits", "norms", "code", "maps"; an empty group is absent); gpu: PREFLIGHT_GPU_KEYS;
# module_observations: where the imported modules were loaded from, as sorted text; code_loaded: the study's code files
# that were loaded.
PREFLIGHT_RECORD_FORMAT = "s1_preflight_v1"
PREFLIGHT_RECORD_KEYS = ("format", "step", "binding_sha256", "code_sha256", "package_sha256", "rehashed", "versions",
                         "gpu", "disk_free_bytes", "platform", "settings_readback", "module_observations",
                         "preflight_seconds", "code_loaded")
PREFLIGHT_GPU_KEYS = ("available", "count", "name", "capability")
PREFLIGHT_VERSION_KEYS = ("python", "torch", "cuda", "cudnn", "torchvision", "timm", "numpy", "Pillow", "gpu")

# The files of a step, in the order in which they are written.
# Cache step: <stem>.part (raw float32 little-endian, batches appended in order), <stem>.journal.jsonl (one line per
# batch, flushed and fsync'd), then <stem>.npy and <stem>.meta.json (each created exclusively), then <stem>.marker.json
# (exclusive .tmp, renamed). V-step / V5 step: <stem>.part and <stem>.journal.jsonl (the stream, VSTREAM below), then
# <stem>.v.npz (numeric arrays only; loadable with allow_pickle=False) and <stem>.vmeta.json, then the marker.
# Preflight: <stem>.json and <stem>.marker.json.
SUFFIX = {"part": ".part", "journal": ".journal.jsonl", "npy": ".npy", "meta": ".meta.json", "marker": ".marker.json",
          "vraw": ".v.npz", "vmeta": ".vmeta.json", "preflight": ".json", "refused": ".refused.json"}
# A REFUSED step writes <stem>.refused.json, if it can, before exiting with EXIT_REFUSED; it is not a declared output.
# DECLARED: the files a marker's "files" map must list for each outcome (the marker itself excluded).
DECLARED = {"preflight": ("preflight",),
            "cache_complete": ("part", "npy", "meta", "journal"),
            "cache_failed": ("journal",),
            "vstep_complete": ("part", "vraw", "vmeta", "journal"),
            "vstep_failed": ("journal",),
            "vstep_skipped": (),
            "v5_complete": ("part", "vraw", "vmeta", "journal"),
            "v5_failed": ("journal",)}
# A FAILED cache, V-step or V5 step also lists its .part exactly when its journal has at least one line; a FAILED step
# with an empty journal lists no .part. No other file may be listed.
OPTIONAL_PART_WHEN_JOURNAL = ("cache_failed", "vstep_failed", "v5_failed")


def declared_key(kind, outcome):
    """The DECLARED key of a marker: e.g. ("cache", "COMPLETE") -> "cache_complete"; the preflight has one key."""
    if kind == "preflight":
        if outcome != COMPLETE:
            raise ValueError("a preflight marker is COMPLETE or the preflight is REFUSED")
        return "preflight"
    key = f"{kind}_{outcome.lower()}"
    if key not in DECLARED:
        raise ValueError(f"no declared files for {kind} {outcome}")
    return key


# Journal line (one JSON object per line, keys exactly these):
JOURNAL_KEYS = ("batch", "first_cell", "n_cells", "sha256", "seconds")
# batch: 0-based batch index within the step; first_cell: for a cache step, the flat index of the batch's first cell
# in the cache's cell order; for a V-step or V5 step, the stream offset of the batch's first value (VSTREAM); n_cells:
# its value count; sha256: uppercase SHA-256 of the batch's float32 little-endian bytes; seconds: time of the forward
# pass, reported only.

MARKER_FORMAT = "s1_step_marker_v1"
MARKER_KEYS = ("format", "step", "kind", "outcome", "args", "files", "reason", "error", "settings_readback", "timing")
# args = the binding step's "args" plus "binding_sha256" (the binding cannot hold its own hash), keys exactly:
MARKER_ARGS = {"preflight": ("binding_sha256",),
               "cache": ("cache_id", "checkpoint_sha256", "binding_sha256"),
               "vstep": ("cache_id", "checkpoint_sha256", "binding_sha256"),
               "v5": ("task", "bank", "checkpoint_sha256_m", "checkpoint_sha256_u", "binding_sha256")}
# files: {file name: uppercase SHA-256} of the step's own written files except the marker itself (DECLARED).
# reason: None for COMPLETE; a short text for FAILED / SKIPPED. error: None, or {"type", "message", "traceback_tail"}.
# settings_readback: {"start": {...}, "end": {...}}, the numerical settings at both ends of the process.
TIMING_KEYS = ("segment_seconds", "segment_forwards", "batch0_seconds", "load_seconds", "prep_seconds")
# timing (reported only): segment_forwards counts values (cells), not batches; prep_seconds is the image-preparation
# time. Every marker carries exactly TIMING_KEYS; a value that was not measured is null. The preflight keeps its own
# duration in its record (preflight_seconds), not in the marker.


def empty_timing():
    """The contract's timing schema with nothing measured: every TIMING_KEYS key, null."""
    return {k: None for k in TIMING_KEYS}


# Fields that every cache's .meta.json carries beside s1_cache.REQUIRED. The reader compares each value: cache_id and stem
# with the binding's entry; binding_sha256 with the digest of the binding's original bytes; package_sha256 with the
# binding's inputs.package; device with CACHE_DEVICE. code_loaded and code_loaded_final are the study's code files that
# were loaded at the start and at the end.
CACHE_RUN_META = ("cache_id", "stem", "binding_sha256", "device", "package_sha256", "code_loaded",
                  "code_loaded_final")
# The stream block of the same file, compared with the journal and the .part (names, hashes, counts, batch size).
CACHE_STREAM_META_KEYS = ("part", "part_sha256", "journal", "journal_sha256", "n_batches", "n_cells", "batch_size")
# The device type of every cache and V-step. The GPU itself is identified in the preflight record's gpu block.
CACHE_DEVICE = "cuda"

# The stream of a V-step. The scoring computer writes raw values only; the criteria V1 to V5 are computed from them later,
# on another computer. <stem>.v.npz members, per V-case label L (a short ASCII id, [A-Za-z0-9_.-]):
#   f"{L}__recomputed"  float32 (m,)  the recomputed scores, in the case's cell order
#   f"{L}__cells"       int64 (m,)   for pair caches the flat cell r * B + d of each value; for vectors the row index
#   f"{L}__batches"     int64 (b+1,) batch boundaries into the case's values (0, ..., m)
# and no other member.
VMETA_FORMAT = "s1_vraw_v1"
VMETA_KEYS = ("format", "step", "binding_sha256", "cache_id", "order", "stream", "cases", "code_loaded",
              "code_loaded_final")
STREAM_KEYS = ("part_sha256", "n_values", "offsets")
# vmeta: {"format": VMETA_FORMAT, "step": <stem>, "binding_sha256", "cache_id": str | None (V5),
#   "order": [L, ...] (the stream order of the cases),
#   "stream": {"part_sha256": SHA-256 of <stem>.part, "n_values": int, "offsets": {L: [start, end]}},
#   "cases": {L: {"criterion": "V1".."V5", "map_ref": MAP_REF | None, "donors": [...] | None, "note": str}}}
# VSTREAM rule (every clause must hold):
#  1. the npz is <stem>.v.npz and vmeta["step"] == <stem>; vmeta's keys, the npz's members and vmeta["cases"] name the
#     same labels, and vmeta["order"] lists each label once;
#  2. offsets are contiguous in order: the first starts at 0, each starts where the previous ends, the last ends at
#     n_values, and end - start == len(f"{L}__recomputed");
#  3. the .part bytes are exactly the concatenation, in order, of each case's f"{L}__recomputed" float32 little-endian
#     bytes, and SHA-256(.part) == stream["part_sha256"] == the marker's files[<stem>.part];
#  4. the journal's batches, in order, are each case's batches in order: for case L with boundaries b_0..b_j, journal
#     lines carry first_cell = start_L + b_i and n_cells = b_{i+1} - b_i, batch numbers 0, 1, 2, ... without gaps,
#     and sha256 == SHA-256 of that slice of the .part;
#  5. the marker's files map hashes .part, .v.npz, .vmeta.json and .journal.jsonl with the bytes on disk.


def stream_offsets(order, lengths):
    """VSTREAM clause 2: {L: [start, end]} for the cases in order, from {L: value count}."""
    out, at = {}, 0
    for lab in order:
        n = int(lengths[lab])
        if n < 0:
            raise ValueError(f"negative length for {lab}")
        out[lab] = [at, at + n]
        at += n
    return out


# Banks, map kinds and the map archive. s1_maps.py defines the maps.
SEEDS = (2026, 2027, 2028)                         # = s1_maps.SEEDS
K = 500                                            # = s1_maps.K
K_BRIDGE = 50                                      # O2: the historical maps R_1..R_50 (protocol section 6)
FULL_BANK_ID = 0                                   # s1_maps names no ID for the full bank
E5A_BANK_ID, E5A3_BANK_ID = 1, 2                   # = s1_maps.BANK_ID["e5a"], ["e5a3"]
FOLD_BANK_BASE, N_FOLDS = 100, 44                  # fold f (1..44) is bank_id 100 + f (protocol section 6)
REDUCED_BANK = "busi_grouped"                      # the only bank with reduced banks
MAP_KINDS = ("L", "rand", "R", "S", "R_reduced", "U")
MAP_DTYPE = {"L": "<i8", "rand": "<i8", "R": "<i8", "S": "<i8", "R_reduced": "<i8", "U": "<f8"}
# Archive positions -> identity. Key: (file role, member); value: (kind, bank rule, axes). The bank rule is "full"
# (bank_id 0), an explicit reduced bank_id, "fold" (100 + the fold axis' value + 1), or None (masks: no bank). The axes
# name the leading dimensions of the member, which MAP_REF["index"] selects in order (a prefix of them). A map's identity
# follows from its position alone, so a wrong reference is found without trusting what the reference says.
ARCHIVE_MEMBERS = {
    ("maps", "L"): ("L", "full", ("seed",)),
    ("maps", "rand"): ("rand", "full", ("seed",)),
    ("maps", "S"): ("S", "full", ("seed", "k")),
    ("maps", "R"): ("R", "full", ("k",)),
    ("reduced", "e5a_L"): ("L", E5A_BANK_ID, ("seed",)),
    ("reduced", "e5a_R"): ("R_reduced", E5A_BANK_ID, ("k",)),
    ("reduced", "e5a3_L"): ("L", E5A3_BANK_ID, ("seed",)),
    ("reduced", "e5a3_R"): ("R_reduced", E5A3_BANK_ID, ("k",)),
    ("reduced", "fold_L"): ("L", "fold", ("fold", "seed")),
    ("reduced", "fold_R"): ("R_reduced", "fold", ("fold", "k")),
    ("masks", None): ("U", None, ("k",)),
}
# The archive's own record of each reduced bank's allowed IDs: e5a_allowed and e5a3_allowed list them;
# fold f's allowed IDs are the bank IDs where fold_removed[f - 1] is False.
ARCHIVE_ALLOWED = {E5A_BANK_ID: "e5a_allowed", E5A3_BANK_ID: "e5a3_allowed", "fold": "fold_removed"}
_FILE_RE = (("maps", re.compile(r"^maps_(cbis_calcs|cbis_masses)_(busi_grouped|busbra)\.npz$")),
            ("reduced", re.compile(r"^reduced_(cbis_calcs|cbis_masses)\.npz$")),
            ("masks", re.compile(r"^masks_(cbis_calcs|cbis_masses)\.npy$")))


def archive_file(name):
    """(role, task, bank) of an archive file name; ValueError for any other name."""
    for role, rx in _FILE_RE:
        m = rx.match(name)
        if m:
            g = m.groups()
            return role, g[0], (g[1] if role == "maps" else REDUCED_BANK if role == "reduced" else None)
    raise ValueError(f"not a map archive file: {name!r}")


def implied_ref(file, member, index):
    """The identity an archive position implies, from the layout alone and never from a reference:
    {"kind", "task", "bank", "bank_id", "seed", "k", "stack"}. index: a list of ints selecting a prefix of the member's
    axes. seed: SEEDS[i] when the seed axis is selected, else None. k: i + 1 when the k axis is selected, else None.
    stack: True when the member has a k axis that is not selected; the reference's k (1..K) then names the stack of
    the FIRST k maps (k = K: all of them; k = 50: R_1..R_50, the historical maps of O2)."""
    role, task, bank = archive_file(file)
    if (role, member) not in ARCHIVE_MEMBERS:
        raise ValueError(f"{file}: no member {member!r} in the archive layout")
    kind, rule, axes = ARCHIVE_MEMBERS[(role, member)]
    if not isinstance(index, list) or any(type(i) is not int or i < 0 for i in index) or len(index) > len(axes):
        raise ValueError(f"{file}:{member}: index {index!r} is not a list of at most {len(axes)} non-negative ints")
    sel = dict(zip(axes, index))
    if "seed" in sel and sel["seed"] >= len(SEEDS):
        raise ValueError(f"{file}:{member}: seed index {sel['seed']} out of range")
    if "k" in sel and sel["k"] >= K:
        raise ValueError(f"{file}:{member}: k index {sel['k']} out of range")
    if "fold" in sel and sel["fold"] >= N_FOLDS:
        raise ValueError(f"{file}:{member}: fold index {sel['fold']} out of range")
    if rule == "fold":
        if "fold" not in sel:
            raise ValueError(f"{file}:{member}: a fold member needs its fold selected")
        bank_id = FOLD_BANK_BASE + sel["fold"] + 1
    else:
        bank_id = FULL_BANK_ID if rule == "full" else rule
    seed = SEEDS[sel["seed"]] if "seed" in sel else None
    k = sel["k"] + 1 if "k" in sel else None
    return {"kind": kind, "task": task, "bank": bank, "bank_id": bank_id, "seed": seed, "k": k,
            "stack": "k" in axes and "k" not in sel}


# The order of a stack. "The first k maps" are the member's leading k entries along its k axis, in array order: entry
# k - 1 is R_k, S_k, the reduced-bank R_k or u_k of s1_maps.py. k must be a Python int (bool refused) with 1 <= k <= K;
# anything else is refused. O2 uses k = K_BRIDGE = 50.
#
# The maps behind an O2 row. O2 compares S1 scores with scores that were saved earlier, so the maps of the earlier run
# must be known. "historical_maps" of a row is None (no saved maps) or {"rel", "sha256", "class", "record": {"rel",
# "sha256"}} with class "saved_during_run" or "reconstructed", each with its supporting record. A map file alone does not
# show that the earlier run used it; the wording of the class says what the comparison shows, and it goes into every O2
# output. Any difference between the maps refuses the row.
O2_HISTORICAL_MAPS = ("saved_during_run", "reconstructed", "none")
O2_CLASS_WORDING = {
    "saved_during_run": ("equal to the map file saved during the original run, as its supporting record states; the "
                         "record, not the file's existence, carries the execution provenance"),
    "reconstructed": ("equal to a map reconstructed after the runs (its record); this verifies that comparison only "
                      "and does not establish which maps the original execution used"),
    "none": ("no saved comparator: R_1..R_k are the historical generator's maps generated now; generator-only "
             "correspondence, a limited reproducibility check that does not establish what the original execution "
             "used")}
# An O2 row without maps (fv2_absent, fv2_bypass, standalone_m) uses no donor map, so the "none" wording above (maps
# generated now) does not describe it; it gets this wording instead.
O2_NO_DONOR = "no_donor_map"
O2_NO_DONOR_WORDING = "this row uses no donor map; no map comparator applies"


def ref_matches_position(ref, implied):
    """The fields on which a MAP_REF disagrees with its archive position (empty when it agrees). For a stack the
    reference's k must be an int 1..K (the first k maps); otherwise it must equal the implied k."""
    bad = [f for f in ("kind", "task", "bank", "bank_id", "seed")
           if canonical_json(ref.get(f)) != canonical_json(implied[f])]
    k = ref.get("k")
    if implied["stack"]:
        if type(k) is not int or not 1 <= k <= K:
            bad.append("k")
    elif canonical_json(k) != canonical_json(implied["k"]):
        bad.append("k")
    return bad


MAP_REF_KEYS = ("file", "file_sha256", "member", "index", "task", "bank", "bank_id", "kind", "seed", "k", "allowed")
# A MAP_REF must agree with implied_ref(file, member, index) on kind, task, bank, bank_id, seed and k (masks: bank and
# bank_id None). "allowed": None for a full bank (bank_id 0) and for masks; otherwise the reduced bank's sorted allowed
# IDs, which must equal BOTH the archive's own record (ARCHIVE_ALLOWED) and s1_maps' recomputation for that bank_id.
# Every donor of a loaded map must be an allowed ID. A map whose donors all happen to lie in another bank's allowed
# IDs is still refused when its archive position implies a different bank_id (the wrong-bank case).

# The public names of s1_bind (not in this package), the only reader of the caches of the first job.
# load_bound(cache_id, built, copy, copy_hashes=None, *, archive=None, device=None) -> s1_cache.Cache. archive is
#   required for an fv2_bypass cache (its matched donors are read through load_map) and ignored otherwise. device: the
#   run device that the metadata must name; None means CACHE_DEVICE.
# load_map(ref, built, archive) -> (values, allowed): values is int64 (n,) for one map, int64 (k, n) for a stack (the
#   k axis unselected: the first k maps), float64 (n,) or (k, n) for kind "U"; allowed is a sorted int64 array, or
#   None for a full bank or masks.
# built: the folder holding S1_BINDING.json; copy: the copied job root (its s1/ tree); archive: the map archive folder;
# copy_hashes: {rel path: SHA-256} of the copied files, when given.
BIND_API = ("load_bound", "load_map", "BindError")

# The binding's "datasets" block: what each dataset must be, derived from the input files and never from the output of a
# scoring step:
#   {name: {"split": {"rel", "sha256"}, "norm": {"rel", "sha256"}, "norm_values": {"mean": float, "std": float},
#           "transform_record": TRANSFORM_RECORD, "transform_sha256": transform_sha256(TRANSFORM_RECORD)}}
# norm_values are parse_norm_stats() of the norm file's bytes. Each scoring step records the transform of the dataset that
# it built (s1_common.transform_record); the reader compares it, and the SHA-256 of the norm file, with this block.
DATASET_NAMES = ("cbis_calcs", "cbis_masses", "busi_grouped", "busbra")   # names of build_dataset (src/data/datasets.py)
EVAL_TRANSFORM_STEPS = ("torchvision.transforms.transforms.ToTensor",
                        "torchvision.transforms.transforms.Normalize",
                        "src.data.datasets.RepeatChannels")          # the steps of get_eval_transforms
TRANSFORM_KEYS = ("datasets_py_sha256", "steps", "mean", "std")


def parse_norm_stats(text):
    """(mean, std) as datasets.load_norm_stats reads them (lines 'key=value', float()); empty lines are skipped here."""
    stats = {}
    for line in text.splitlines():
        if line.strip():
            key, val = line.strip().split("=")
            stats[key] = float(val)
    return stats["mean"], stats["std"]


def transform_record(datasets_py_sha256, steps, mean, std):
    """The one form of a transform's description: class paths of its steps (never repr(), which can hold a memory
    address), and the Normalize step's mean and std as lists of floats."""
    return {"datasets_py_sha256": str(datasets_py_sha256), "steps": [str(s) for s in steps],
            "mean": [float(v) for v in mean], "std": [float(v) for v in std]}


def transform_sha256(record):
    if sorted(record) != sorted(TRANSFORM_KEYS):
        raise ValueError(f"transform record keys {sorted(record)}")
    return sha256_bytes(canonical_json(record).encode("ascii"))


# Row and donor keys per kind of cache (s1_cache.MODES): "pair" (rows x donors), "row" (per-image mammography or per-row
# vector), "row_matched" (fv2_bypass: per row with its matched donor), "bank" (per-image ultrasound). Only the listed
# ultrasound-bank caches may have row_keys_sha256 None; their order and identity are checked instead by
# donor_keys_sha256 (required) and by every donor key's image SHA-256 in the meta (image_sha256 must hold exactly the
# bank's files).
ROWLESS = {("bank", "standalone_u")}                # (kind, mode) pairs whose row_keys_sha256 is None
DONORLESS_KINDS = ("row",)                          # donor_keys_sha256 is None exactly for these kinds


def key_hashes_required(kind, mode):
    """(row_keys_sha256 required, donor_keys_sha256 required) for a cache of this kind and mode."""
    return ((kind, mode) not in ROWLESS, kind not in DONORLESS_KINDS)


# After the job, stage E judges V1 to V5 from the raw values, and stage D computes the statistics.
# S1_EVIDENCE_ACCEPTANCE.json lets stage D start: {"format": "s1_evidence_acceptance_v1", "evidence_sha256",
# "binding_sha256", "outcome": "ACCEPTED", "reviewer_record": <reference of the review record>}. It names the exact record
# of stage E and the exact binding, and stage D refuses unless these and the bytes that it reads all agree.
ACCEPTANCE_FORMAT = "s1_evidence_acceptance_v1"
ACCEPTANCE_KEYS = ("format", "evidence_sha256", "binding_sha256", "outcome", "reviewer_record")

VERDICTS = ("PASS", "MISS", "NOT_RUN")              # per V-case, stage E
# Stage E's state of each cache: PENDING is an input whose identity is not in the binding yet ("pending"), never a
# failure; UNUSABLE is a cache that failed or was not shown usable.
CACHE_STATES = ("USABLE", "UNUSABLE", "PENDING")
OUTPUT_STATUS = ("COMPUTED", "BLOCKED", "PENDING", "REFUSED")   # per output set, stage D
# REFUSED: the entry disagrees with the binding or the records (invalid). BLOCKED: an input is bound but failed or was
# not shown usable. PENDING: every unmet input traces to a PENDING identity, directly or through the pending V1/V2
# representative of its type; nothing about it is known to be wrong. When several apply: REFUSED > BLOCKED > PENDING,
# with every reason listed. A set in one of these three states is not computed, and it stays in the list.
STATUS_COLUMNS = ("set_id", "output", "experiment", "status", "reason", "file", "sha256")
N_OUTPUT_SETS = 2058                                # plus the O2 rows
LABEL_S1 = "S1, K = 500"
LABEL_O2 = ("S1 lookups of historical maps L and R_1..R_50 (K = 50) against saved bf16 scores; historical bridge, "
            "not a correctness condition")
LABEL_O5 = "map property (no scores)"


# The records that s1_bind_gen writes before the job and the other programs read.
# S1_BINDING.json: {"format": "s1_binding_v1",
#   "models": {model_id: {"family", "task", "bank", "training_rule", "seed", "training_era",
#              "checkpoint": {"rel", "sha256", "origin": {"root", "rel", "bytes", "sha256", "era", "producer",
#                             "record"}},
#              "constructor_config": {"class", "factory", "kwargs", "args" | None,
#                                     "source": {"rel", "sha256"} | None},
#              "modes": [mode, ...]}},
#   "caches": {cache_id: {"stem", "model_id", "mode", "kind", "task", "bank", "family", "training_rule", "seed",
#              "training_era", "checkpoint_sha256", "shape": [...], "row_keys_sha256" | None (ROWLESS only),
#              "donor_keys_sha256" | None (DONORLESS_KINDS only), "matched_donors_ref": MAP_REF | None,
#              "datasets": [name, ...] (the build_dataset names it reads)}},
#   "datasets": {name: {...}}                                    (see "datasets" above),
#   "classes": {name: {"module", "qualname", "source": {"rel", "sha256"}}}   (where each model class is imported from),
#   "inputs": {"images": {rel: sha}, "splits": {rel: sha}, "norms": {rel: sha}, "code": {rel: sha},
#              "package": {rel: sha} (the programs of the job itself, apart from the study's code),
#              "maps": {file: sha}, "maps_outcome_sha256", "tests_outcome_sha256", "vcases_sha256"},
#   "draws": {task: digest_uppercase | "PENDING"},
#   "pending": {model_id: {"reason": str, "caches": {cache_id: {"task", "bank", "family", "mode", "training_rule",
#              "seed"}}}} (models whose file is not fixed yet; their caches are absent from "caches". Every output set that
#              names one, and every pair cache of a type whose V1/V2 representative is one, is PENDING with the reason),
#   "steps": [{"n", "kind", "stem", "args": {...}, "needs": [...]}, ...],     (exactly N_STEPS, in run order)
#   "loaded": {...}                                              (LOADED_KEYS below)}
# images: rel is the dataset row's own "output_path" as build_dataset opens it, relative to the run root; each cache's
# meta image_sha256 maps those same rel paths to SHA-256.
BINDING_NAME, BINDING_FORMAT = "S1_BINDING.json", "s1_binding_v1"
BINDING_KEYS = ("format", "models", "caches", "datasets", "classes", "inputs", "draws", "pending", "steps", "loaded")
BINDING_INPUT_KEYS = ("images", "splits", "norms", "code", "package", "maps", "maps_outcome_sha256",
                      "tests_outcome_sha256", "vcases_sha256")
# Which code files were compared, and which were loaded, are recorded apart. inputs.code: every code file, compared on
# disk by its SHA-256 (code_sha256 means this set). loaded.code_loaded: exactly those of them that Python is expected to
# have loaded at LOADED_BOUNDARY; loaded.code_disk_only: the others. These sets were found before the job by importing the
# code on another computer; "evidence" names that record.
# after_construction: for every model family, the files that are loaded only when a model of that family is built (concat
# and trusted_mv: build_model imports fusion_baselines.py when it is called; others none). After model work, the loaded
# files must be the initial set plus the additions of the families built (expected_loaded). The additions of a failed
# build are allowed and not required.
LOADED_KEYS = ("boundary", "code_loaded", "code_disk_only", "after_construction", "evidence")
LOADED_EVIDENCE_KEYS = ("record_name", "record_sha256")
LOADED_BOUNDARY = "after s1_preflight.bound_imports, before any model, dataset or scoring work (D19)"
MODEL_KEYS = ("family", "task", "bank", "training_rule", "seed", "training_era", "checkpoint", "constructor_config",
              "modes")
CHECKPOINT_KEYS = ("rel", "sha256", "origin")
ORIGIN_KEYS = ("root", "rel", "bytes", "sha256", "era", "producer", "record")
CONSTRUCTOR_KEYS = ("class", "factory", "kwargs", "args", "source")
SOURCE_KEYS = ("rel", "sha256")
CACHE_KEYS = ("stem", "model_id", "mode", "kind", "task", "bank", "family", "training_rule", "seed", "training_era",
              "checkpoint_sha256", "shape", "row_keys_sha256", "donor_keys_sha256", "matched_donors_ref", "datasets")
DATASET_KEYS = ("split", "norm", "norm_values", "transform_record", "transform_sha256")
CLASS_KEYS = ("module", "qualname", "source")
STEP_KEYS = ("n", "kind", "stem", "args", "needs")
# S1_VCASES.json: {"format": "s1_vcases_v1", "cases": [{"id", "criterion", "step", "label", "cache_ids", "map_ref",
#   "cells" | "rows" | None, "scope": str}]}
# S1_RESOLUTION.json: {"format": "s1_resolution_v1", "sets": [{"set_id", "output", "experiment", "task", "bank",
#   "family", "training_rule", "seed", "mode", "fold", "caches": {role: cache_id}, "maps": {role: MAP_REF},
#   "intervals": [quantity, ...], "requires": [vcase_id, ...]}], "o2_rows": [...]}
#   Every MAP_REF of an entry, masks (U) excepted, must carry expected_bank_id(output, fold) and agree with its
#   archive position (implied_ref): an O10 entry using O9's map, or fold 5's map named as fold 12, is REFUSED.


def expected_bank_id(output, fold):
    """The bank an output set's maps must index (protocol section 6): O9 the BUSI bank without three complete groups, O10
    without three images only, O11 without group f (100 + f); every other output the full bank."""
    if output == "O9":
        return E5A_BANK_ID
    if output == "O10":
        return E5A3_BANK_ID
    if output == "O11":
        if type(fold) is not int or not 1 <= fold <= N_FOLDS:
            raise ValueError(f"O11 needs a fold 1..{N_FOLDS}, got {fold!r}")
        return FOLD_BANK_BASE + fold
    return FULL_BANK_ID
# S1_RESOLUTION.json "o2_rows" add "historical_maps" (see "The maps behind an O2 row" above); the map file holds L, then
#   R_1..R_k, rows in test order.
# S1_VALIDATION_EVIDENCE.json (stage E): {"format": "s1_evidence_v1", "vcases": {id: {"verdict", "quantities"}},
#   "usable": {cache_id: {"usable": bool, "state": CACHE_STATES, "reasons": [...]}},
#   "pending": {cache_id: reason} (copied from the binding; no V-step ran for these), "readback_equal_probe":
#   {step: bool}, "preflight": {"step", "outcome", "readback_equal_probe"}, "probe": {"readback_sha256",
#   "record_sha256"}, "readback_problems": {step: [reasons]} (from readback_problems below)}
# V5's precision (protocol, sections 2 and 8): late averaging is (p_m + p_u) / 2 in float32, autocast off, and
# LateFusionBaseline.predict returns float32. With any other dtype the V5 step fails; nothing is converted.
V5_DTYPE = "<f4"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest().upper()


def _canonical_rel(rel):
    """Is REL a canonical relative POSIX path (no backslash, colon, empty, '.' or '..' part; not absolute)?"""
    if not isinstance(rel, str) or not rel or "\\" in rel or ":" in rel or rel.startswith("/"):
        return False
    return all(p not in ("", ".", "..") for p in rel.split("/"))


def loaded_problems(binding):
    """What is wrong with the binding's "loaded" block (an empty list when nothing is). Required: exactly LOADED_KEYS; the
    boundary LOADED_BOUNDARY; code_loaded and code_disk_only sorted lists of unique canonical relative paths, code_loaded
    not empty, the two disjoint and together exactly the keys of inputs.code, no path of another project;
    after_construction names exactly the families of the binding's models, each with a sorted list of unique paths of
    code_disk_only; evidence has a record name and an upper-case SHA-256."""
    if not isinstance(binding, dict):
        return ["the binding is not an object"]
    inputs = binding.get("inputs")
    lo, code = binding.get("loaded"), inputs.get("code") if isinstance(inputs, dict) else None
    if not isinstance(lo, dict) or sorted(lo) != sorted(LOADED_KEYS):
        return [f"loaded is not an object with exactly {list(LOADED_KEYS)}"]
    if not isinstance(code, dict) or not code:
        return ["inputs.code is not a non-empty object"]
    p, sets = [], {}
    if lo["boundary"] != LOADED_BOUNDARY:
        p.append("loaded.boundary is not the contract's D19 boundary")
    for k in ("code_loaded", "code_disk_only"):
        v = lo[k]
        if not isinstance(v, list) or any(not _canonical_rel(r) for r in v) or v != sorted(set(v)):
            p.append(f"loaded.{k} is not a sorted list of unique canonical relative paths")
            v = [r for r in v if isinstance(r, str)] if isinstance(v, list) else []
        if any("<name of another project>" in r.lower() for r in v):
            p.append(f"loaded.{k} names a file of another project")
        sets[k] = set(v)
    if not sets["code_loaded"]:
        p.append("loaded.code_loaded is empty")
    both = sets["code_loaded"] & sets["code_disk_only"]
    if both:
        p.append(f"loaded: in both sets: {sorted(both)[:5]}")
    union = sets["code_loaded"] | sets["code_disk_only"]
    if union != set(code):
        p.append(f"loaded: the two sets are not exactly inputs.code (unknown {sorted(union - set(code))[:5]}, "
                 f"unaccounted {sorted(set(code) - union)[:5]})")
    models = binding.get("models")
    fams = sorted({m["family"] for m in models.values() if isinstance(m, dict) and isinstance(m.get("family"), str)}
                  ) if isinstance(models, dict) else []
    ac = lo["after_construction"]
    if not isinstance(ac, dict) or sorted(ac) != fams:
        p.append(f"loaded.after_construction does not name exactly the binding's families {fams}")
    else:
        for fam, add in sorted(ac.items()):
            if not isinstance(add, list) or any(not _canonical_rel(r) for r in add) or add != sorted(set(add)) or \
                    not set(add) <= sets["code_disk_only"]:
                p.append(f"loaded.after_construction[{fam!r}] is not a sorted list of unique disk-only paths")
    ev = lo["evidence"]
    if not isinstance(ev, dict) or sorted(ev) != sorted(LOADED_EVIDENCE_KEYS) or \
            not (isinstance(ev.get("record_name"), str) and ev["record_name"].strip()) or \
            not (isinstance(ev.get("record_sha256"), str) and len(ev["record_sha256"]) == 64
                 and all(c in "0123456789ABCDEF" for c in ev["record_sha256"])):
        p.append("loaded.evidence is not the fixture record's name and upper-case SHA-256")
    return p


def expected_loaded(binding, built=(), attempted=()):
    """(required, permitted) loaded files after building models of the families `built`, and after failed builds of the
    families `attempted`. Required (a sorted list) is code_loaded plus the after_construction additions of every built
    family; permitted (a set) also holds those of the attempted families, because a failed build may or may not have
    loaded them. A family the block does not name raises ValueError."""
    lo = binding["loaded"]
    ac, req, opt = lo["after_construction"], set(lo["code_loaded"]), set()
    for group, fams in ((req, built), (opt, attempted)):
        for fam in fams:
            if fam not in ac:
                raise ValueError(f"family {fam!r} has no after_construction entry in the binding")
            group.update(ac[fam])
    return sorted(req), req | opt


def probe_identity_problems(rec, binding):
    """What is wrong with the code files in the record of the probe (an empty list when nothing is). The probe is an
    earlier run that builds models of every family. Required: closure.loaded and closure.disk_only are the two sets
    of the binding with their SHA-256; the configurations cover exactly the binding's families; code_loaded_after of each
    configuration is the expected set after all families built so far; code_loaded_final is the initial set plus the
    additions of every family."""
    p = loaded_problems(binding)
    if p:
        return p
    if not isinstance(rec, dict):
        return ["the probe record is not an object"]
    lo, code = binding["loaded"], binding["inputs"]["code"]
    cl = rec.get("closure")
    if not isinstance(cl, dict) or cl.get("loaded") != {r: code[r] for r in lo["code_loaded"]}:
        p.append("closure.loaded is not the binding's expected loaded set with its bound hashes")
    if not isinstance(cl, dict) or cl.get("disk_only") != {r: code[r] for r in lo["code_disk_only"]}:
        p.append("closure.disk_only is not the binding's disk-only sources with their bound hashes")
    fams = sorted(lo["after_construction"])
    cfgs = rec.get("configs") if isinstance(rec.get("configs"), list) else []
    if sorted({c.get("family") for c in cfgs if isinstance(c, dict)}) != fams or \
            any(not isinstance(c, dict) for c in cfgs):
        p.append(f"the probe's configurations do not cover exactly the binding's families {fams}")
        return p
    done = []
    for i, c in enumerate(cfgs):
        done.append(c["family"])
        if c.get("code_loaded_after") != expected_loaded(binding, done)[0]:
            p.append(f"configs[{i}] ({c['family']}): code_loaded_after is not the cumulative expected set")
    if rec.get("code_loaded_final") != expected_loaded(binding, fams)[0]:
        p.append("code_loaded_final is not the initial set plus every family's additions")
    return p


def canonical_json(obj):
    """The one JSON form that is hashed or compared: sorted keys, no NaN, ASCII, compact separators."""
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


def strict_json_loads(text):
    """json.loads that refuses duplicate keys and NaN/Infinity (every reader of a record uses it)."""
    def pairs(kv):
        out = {}
        for k, v in kv:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out

    def bad(c):
        raise ValueError(f"non-finite JSON constant {c}")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=bad)


def keys_sha256(keys):
    """row_keys_sha256 / donor_keys_sha256 in S1_BINDING.json: SHA-256 of canonical_json(list of keys)."""
    return sha256_bytes(canonical_json(list(keys)).encode("ascii"))


def write_exclusive(path, data):
    """Create a new file and write bytes; an existing file is an error (never overwritten)."""
    with open(path, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


# The rule for the numerical settings of a step.
# A read-back (s1_common.read_settings) is {"switches": {...}, "fp32_precision": {...}, "recorded": {...}}. The probe
# read-back is the one at the start of the probe, taken without a model (PROBE_FORMAT). Each of a step's start and end
# read-backs must equal it exactly (canonical JSON: keys, values and JSON types) after removing only
# recorded.module_training from a model step's end reading. That field is required, exactly [False], at the end of a
# COMPLETE cache, V-step or V5 step; when a non-COMPLETE model step has an end reading, it is absent or exactly [False];
# it is absent from every start reading and from the preflight. A FAILED, SKIPPED or REFUSED step may lack its end
# reading, because no result is computed from it.
READBACK_KEYS = ("switches", "fp32_precision", "recorded")
MODEL_STEP_KINDS = ("cache", "vstep", "v5")
MODULE_TRAINING = "module_training"
PROBE_FORMAT, PROBE_RECORD = "s1_dry_probe_v1", "s1_dry_probe.json"

# The places in the run folder: the binding at s1/S1_BINDING.json and the map files under inputs/s1. Map references and
# the binding's inputs.maps keys are file names without a folder; root_map_rel adds the folder once.
ROOT_BUILT_DIR = OUT                                 # "s1": S1_BINDING.json and S1_VCASES.json, beside the step folders
ROOT_BINDING_REL = f"{ROOT_BUILT_DIR}/{BINDING_NAME}"
ROOT_VCASES_REL = f"{ROOT_BUILT_DIR}/S1_VCASES.json"
ROOT_MAPS_DIR = "inputs/s1"


def read_list(path, accepted_sha256):
    """A list of files with "SHA-256  SIZE  rel" lines, after comparing its own SHA-256: {rel: SHA-256}. Raises
    ValueError (another SHA-256, a malformed line, a duplicate rel)."""
    with open(path, "rb") as fh:
        b = fh.read()
    if sha256_bytes(b) != str(accepted_sha256).upper():
        raise ValueError(f"{path}: SHA-256 {sha256_bytes(b)}, accepted {accepted_sha256}")
    out = {}
    for line in b.decode("ascii").splitlines():
        h, n, rel = line.split("  ", 2)
        if not (len(h) == 64 and n.isdigit()) or rel in out:
            raise ValueError(f"{path}: malformed or repeated line {line[:80]!r}")
        out[rel] = h.upper()
    return out


def root_map_rel(name):
    """The run-root path of an archive-relative map file name: ROOT_MAPS_DIR/<name>, the prefix applied once. A name
    with a folder part (the prefix already applied, or any other path) or an unsafe name is refused (ValueError)."""
    if not isinstance(name, str) or "/" in name or "\\" in name:
        raise ValueError(f"not an archive-relative map file name: {name!r}")
    return f"{ROOT_MAPS_DIR}/{part(name)}"


def run_outputs(kind, stem):
    """(marker, outputs) of one step in the run list, as POSIX paths in the run folder: outputs = the marker, then the
    files that every non-REFUSED outcome of the kind writes (DECLARED), sorted. So a cache or V5 step lists its journal,
    a V-step only its marker (a SKIPPED V-step writes nothing else), the preflight its record."""
    if kind not in KINDS:
        raise ValueError(f"no S1 step kind {kind!r}")
    part(stem)
    keys = [k for k in DECLARED if k == kind or k.startswith(kind + "_")]
    common = set.intersection(*(set(DECLARED[k]) for k in keys))
    marker = f"{SUBDIR[kind]}/{stem}{SUFFIX['marker']}"
    return marker, [marker] + sorted(f"{SUBDIR[kind]}/{stem}{SUFFIX[r]}" for r in common)


def readback_form_problems(rb, what):
    """The read-back's own form: exactly READBACK_KEYS, each an object."""
    if not isinstance(rb, dict) or sorted(rb) != sorted(READBACK_KEYS):
        got = sorted(rb) if isinstance(rb, dict) else type(rb).__name__
        return [f"{what}: keys {got}, the contract's are {sorted(READBACK_KEYS)}"]
    return [f"{what}: {k} is not an object" for k in READBACK_KEYS if not isinstance(rb[k], dict)]


def _is_false_list(v):
    return isinstance(v, list) and len(v) == 1 and v[0] is False


def readback_problems(kind, outcome, readback, probe):
    """Why a step's settings_readback does not equal the probe read-back under the rule above ([] when it does)."""
    out = readback_form_problems(probe, "probe read-back")
    if not out and MODULE_TRAINING in probe["recorded"]:
        out.append("probe read-back: holds recorded.module_training; it must be taken without a model")
    if out:
        return out
    if not isinstance(readback, dict) or sorted(readback) != ["end", "start"]:
        return ["settings_readback is not exactly {start, end}"]
    want = canonical_json(probe)
    for side in ("start", "end"):
        rb = readback[side]
        if rb is None:
            if not (side == "end" and outcome != COMPLETE):
                out.append(f"{side} read-back missing")
            continue
        form = readback_form_problems(rb, f"{side} read-back")
        if form:
            out += form
            continue
        recorded = dict(rb["recorded"])
        has_mt = MODULE_TRAINING in recorded
        mt = recorded.pop(MODULE_TRAINING, None)
        model_end = side == "end" and kind in MODEL_STEP_KINDS
        if model_end and outcome == COMPLETE and not has_mt:
            out.append("end read-back: recorded.module_training missing at the end of a completed model step")
        elif model_end and has_mt and not _is_false_list(mt):
            out.append(f"end read-back: recorded.module_training {mt!r}, required [False]")
        elif not model_end and has_mt:
            out.append(f"{side} read-back: recorded.module_training present where no model is held")
        if canonical_json({"switches": rb["switches"], "fp32_precision": rb["fp32_precision"],
                           "recorded": recorded}) != want:
            out.append(f"{side} read-back differs from the probe read-back")
    return out
