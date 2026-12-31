"""Shared functions of the scoring programs for the stored scores (S1) behind Supplementary Tables S24 to S29.

Imported by scores_a.py, which uses:
- the numerical settings (score-cache protocol, section 4): set before a model is built, read back at the start and the
  end of the process, and compared with the required values;
- the forward context (no_grad, autocast off);
- the keys, image paths and transform of the study's dataset class;
- the writers for .npy and JSON files, which never overwrite a file.
EvidenceStream, write_marker and run_step belong to the first job of these analyses, on the original labels, whose
scoring programs are not in this package: a journal with one line per batch, and one outcome record ("marker") per step.

The caller passes torch in; this module never imports it.
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import traceback
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np


def _sibling(name):
    """One module of this folder, by file path (python -I does not put the folder on sys.path); a module of that name
    already loaded from another file is refused."""
    path = Path(__file__).resolve().parent / f"{name}.py"
    mod = sys.modules.get(name)
    if mod is not None:
        if Path(getattr(mod, "__file__", None) or "").resolve() != path:
            raise ImportError(f"{name} is loaded from {getattr(mod, '__file__', None)}, not {path}")
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[name]
        raise
    return mod


C = _sibling("s1_contract")

# The required settings ("B-2" in a message below): five switches with their values. The fp32_precision attributes are
# read back where the installed torch has them, and none may be "tf32".
SWITCHES = (("backends.cuda.matmul.allow_tf32", False), ("backends.cudnn.allow_tf32", False),
            ("matmul_precision", "highest"), ("backends.cudnn.deterministic", True),
            ("backends.cudnn.benchmark", False))
FP32_PRECISION_ATTRS = ("backends.fp32_precision", "backends.cuda.matmul.fp32_precision",
                        "backends.cudnn.fp32_precision", "backends.cudnn.conv.fp32_precision",
                        "backends.cudnn.rnn.fp32_precision", "backends.mkldnn.fp32_precision",
                        "backends.mkldnn.matmul.fp32_precision", "backends.mkldnn.conv.fp32_precision",
                        "backends.mkldnn.rnn.fp32_precision")
_ABSENT = object()


class Refused(Exception):
    """Outcome REFUSED: settings, a hash, identity, keys, layout, an unlisted file, an unbound import or a write error.
    The step exits with EXIT_REFUSED and the job stops."""


def _get(torch, dotted):
    obj = torch
    for part in dotted.split("."):
        obj = getattr(obj, part, _ABSENT)
        if obj is _ABSENT:
            return _ABSENT
    return obj


def _set(torch, dotted, value):
    head, _, last = dotted.rpartition(".")
    setattr(_get(torch, head), last, value)


def apply_settings(torch):
    """Set every switch, before any model is built; no value is inherited from the environment."""
    _set(torch, "backends.cuda.matmul.allow_tf32", False)
    _set(torch, "backends.cudnn.allow_tf32", False)
    torch.set_float32_matmul_precision("highest")
    _set(torch, "backends.cudnn.deterministic", True)
    _set(torch, "backends.cudnn.benchmark", False)


def read_settings(torch, model=None):
    """Read back the five switches, every fp32_precision attribute present (name -> value), and further states that are
    recorded and not judged by check_settings. Plain JSON types only."""
    out = {"switches": {}, "fp32_precision": {}, "recorded": {}}
    for name, _want in SWITCHES:
        v = torch.get_float32_matmul_precision() if name == "matmul_precision" else _get(torch, name)
        out["switches"][name] = None if v is _ABSENT else v
    for name in FP32_PRECISION_ATTRS:
        v = _get(torch, name)
        if v is not _ABSENT:
            out["fp32_precision"][name] = str(v)
    out["recorded"]["grad_enabled"] = bool(torch.is_grad_enabled())
    out["recorded"]["autocast_enabled"] = bool(torch.is_autocast_enabled())
    out["recorded"]["deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
    out["recorded"]["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if model is not None:
        out["recorded"]["module_training"] = sorted({bool(m.training) for m in model.modules()})
    return out


def check_settings(rb):
    """Judge a read-back: each switch exactly its required value (a missing switch is a difference) and no
    fp32_precision attribute 'tf32'. Any difference is REFUSED."""
    bad = [f"{n}={rb['switches'].get(n)!r} (required {w!r})" for n, w in SWITCHES if rb["switches"].get(n) != w]
    bad += [f"{n}={v!r}" for n, v in rb["fp32_precision"].items() if v.lower() == "tf32"]
    if bad:
        raise Refused("settings read-back differs from B-2: " + "; ".join(bad))
    return rb


@contextlib.contextmanager
def forward_context(torch, device_type="cuda"):
    """Every forward pass: under no_grad, with autocast disabled for the device."""
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
        yield


def _write(path, data):
    try:
        C.write_exclusive(path, data)
    except OSError as e:                       # a write error is REFUSED; an existing file included
        raise Refused(f"write failed: {path}: {e}") from e


def json_bytes(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=True, indent=1).encode("ascii") + b"\n"


def write_json(path, obj):
    _write(path, json_bytes(obj))
    return C.sha256_bytes(Path(path).read_bytes())


def write_npy(path, arr):
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    _write(path, buf.getvalue())
    return C.sha256_bytes(Path(path).read_bytes())


def write_marker(out_dir, stem, marker):
    """The step's declared marker, written last: exclusive <stem>.marker.json.tmp, then renamed (os.rename refuses an
    existing target on Windows; elsewhere the target is checked first)."""
    if tuple(sorted(marker)) != tuple(sorted(C.MARKER_KEYS)) or marker["outcome"] not in C.MARKER_OUTCOMES:
        raise Refused(f"marker for {stem} is not of the contract form")
    final = Path(out_dir) / (stem + C.SUFFIX["marker"])
    tmp = Path(str(final) + ".tmp")
    _write(tmp, json_bytes(marker))
    if final.exists():
        raise Refused(f"marker exists: {final}")
    try:
        os.rename(tmp, final)
    except OSError as e:
        raise Refused(f"marker rename failed: {final}: {e}") from e
    return C.sha256_bytes(final.read_bytes())


class EvidenceStream:
    """<stem>.part (raw float32 little-endian, batches appended in order) and <stem>.journal.jsonl (one line per batch,
    keys C.JOURNAL_KEYS). Both are created exclusively; every append is flushed and fsync'd before the next batch.
    The journal is created here and the .part at the first append, so a computational failure before the first batch
    leaves only the journal, which is the file that run_step then lists. An existing .part path is refused here."""

    def __init__(self, out_dir, stem):
        self.part_path = Path(out_dir) / (stem + C.SUFFIX["part"])
        self.journal_path = Path(out_dir) / (stem + C.SUFFIX["journal"])
        if os.path.lexists(self.part_path):
            raise Refused(f"evidence stream not created: {self.part_path} exists")
        try:
            self._journal = open(self.journal_path, "x", encoding="ascii", newline="\n")
        except OSError as e:
            raise Refused(f"evidence stream not created: {e}") from e
        self._part = None
        self.n_batches, self.n_cells = 0, 0

    def append(self, first_cell, values, seconds):
        v = np.asarray(values)
        if v.dtype != np.float32 or v.ndim != 1 or v.size == 0:
            raise ValueError(f"a batch must be a non-empty 1-D float32 vector, got {v.dtype} {v.shape}")
        if first_cell != self.n_cells:
            raise ValueError(f"batch {self.n_batches} starts at cell {first_cell}, expected {self.n_cells}")
        b = v.astype("<f4", copy=False).tobytes(order="C")
        try:
            if self._part is None:
                self._part = open(self.part_path, "xb")
            self._part.write(b)
            self._part.flush()
            os.fsync(self._part.fileno())
            line = {"batch": self.n_batches, "first_cell": int(first_cell), "n_cells": int(v.size),
                    "sha256": C.sha256_bytes(b), "seconds": float(seconds)}
            self._journal.write(json.dumps(line, sort_keys=True, allow_nan=False) + "\n")
            self._journal.flush()
            os.fsync(self._journal.fileno())
        except OSError as e:
            raise Refused(f"evidence write failed: {e}") from e
        self.n_batches += 1
        self.n_cells += v.size

    def close(self):
        for fh in (self._part, self._journal):
            if fh is not None and not fh.closed:
                fh.close()

    def values(self):
        """The .part contents as float32 (after close), for the npy-equals-.part check; none before a first batch."""
        if self._part is None:
            return np.zeros(0, dtype="<f4")
        return np.frombuffer(self.part_path.read_bytes(), dtype="<f4")


def file_hashes(paths):
    return {Path(p).name: C.sha256_bytes(Path(p).read_bytes()) for p in paths if Path(p).exists()}


# What the functions below take from the study's dataset class (src/data/datasets.py): ds.df holds the split file's rows
# of the split in item order; ds[i] is (tensor, int label) and opens the image at row["output_path"]; ds.transform is the
# T.Compose of get_eval_transforms.
TASK_NAMES, BANK_NAMES = ("cbis_calcs", "cbis_masses"), ("busi_grouped", "busbra")


def dataset_keys(ds, name):
    """The dataset's own keys in item order, in the form of s1_cache ([ID, file, label, patient] for a task;
    [ID, file, label] for a bank)."""
    try:
        recs = ds.df.to_dict("records")
        if len(recs) != len(ds):
            raise Refused(f"{name}: {len(recs)} rows in ds.df, {len(ds)} items")
        if name in TASK_NAMES:
            return [[i, PureWindowsPath(str(r["output_path"])).name, int(r["label"]), str(r["patient_id"])]
                    for i, r in enumerate(recs)]
        if name in BANK_NAMES:
            return [[i, str(r["filename"]), int(r["label"])] for i, r in enumerate(recs)]
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        raise Refused(f"{name}: the dataset does not expose its rows as assumed: {type(e).__name__}: {e}") from e
    raise Refused(f"{name}: not a task or a bank")


def image_rels(ds, ids, root, bound_images, name):
    """{id: rel} for the images the dataset opens: each row's own output_path as a relative posix path inside the run
    root, which must be exactly a key of bound_images (the files with a recorded SHA-256). Nothing is matched by file
    name alone."""
    root = Path(root).resolve()
    out = {}
    for i in ids:
        try:
            op = str(ds.df.iloc[int(i)]["output_path"])
        except (AttributeError, KeyError, IndexError, TypeError) as e:
            raise Refused(f"{name}[{i}]: no output_path: {e}") from e
        p = PureWindowsPath(op)
        if p.is_absolute():
            try:
                rel = Path(op).resolve().relative_to(root).as_posix()
            except ValueError:
                raise Refused(f"{name}[{i}]: {op!r} is outside the run root") from None
        else:
            rel = PurePosixPath(*p.parts).as_posix()
        if ".." in PurePosixPath(rel).parts or rel not in bound_images:
            raise Refused(f"{name}[{i}]: image {rel!r} is not bound in inputs.images")
        out[i] = rel
    return out


def transform_record(ds, datasets_py_sha256):
    """The transform of this dataset in the form of s1_contract.transform_record: each step's class path, never repr()
    (RepeatChannels has no repr of its own, so repr() holds a memory address), and the single Normalize step's mean and
    std."""
    try:
        steps = list(ds.transform.transforms)
        names = [f"{type(s).__module__}.{type(s).__qualname__}" for s in steps]
        norm = [s for s in steps if type(s).__name__ == "Normalize"]
        if len(norm) != 1:
            raise Refused(f"{len(norm)} Normalize steps in the transform, expected 1")
        return C.transform_record(datasets_py_sha256, names, list(norm[0].mean), list(norm[0].std))
    except (AttributeError, TypeError, ValueError) as e:
        raise Refused(f"the transform is not readable as assumed: {type(e).__name__}: {e}") from e


def _write_refused(out_dir, stem, kind, args, reason, error):
    """<stem>.refused.json, best effort: the exit code decides, so a failed write is ignored."""
    rec = {"format": C.MARKER_FORMAT, "step": stem, "kind": kind, "outcome": C.REFUSED, "args": args,
           "reason": reason[:2000], "error": error}
    try:
        C.write_exclusive(Path(out_dir) / (stem + C.SUFFIX["refused"]), json_bytes(rec))
    except OSError:
        pass
    return C.EXIT_REFUSED


def run_step(kind, stem, out_dir, args, body):
    """Run one step's body and record its outcome. body(state) does the work and fills state:
    state["files"] (paths written), state["settings_readback"] ({"start", "end"}), state["timing"], and for a cache
    step state["stream"] (the EvidenceStream). Returns the process exit code.
    - body returns normally -> COMPLETE marker, EXIT_OK;
    - Refused, or ANY OSError (a read, write, collision or permission failure anywhere, also inside a helper)
      -> <stem>.refused.json (best effort), EXIT_REFUSED; the job stops. Integrity, settings, identity and write
      failures are never recorded as FAILED, because after FAILED the job continues;
    - any other Exception (Python, CUDA, OOM, strict-load mismatch) -> FAILED marker listing the journal (always
      present: the stream is created before any input or model is loaded) and the .part when the journal has a line,
      EXIT_OK; the job continues;
    - the marker cannot be written (collision, rename or any OSError) -> <stem>.refused.json (best effort),
      EXIT_REFUSED;
    - BaseException that is not an Exception (e.g. KeyboardInterrupt) propagates: a hard crash, files kept."""
    if kind not in C.KINDS or tuple(sorted(args)) != tuple(sorted(C.MARKER_ARGS[kind])):
        raise Refused(f"step {stem}: kind or marker args not of the contract form")
    # every timing field starts as null; the body fills what it measures
    state = {"files": [], "settings_readback": {"start": None, "end": None}, "timing": C.empty_timing()}
    try:
        body(state)
        outcome, reason, error = C.COMPLETE, None, None
    except (Refused, OSError) as e:                 # an OSError is an integrity or write failure, never FAILED
        stream = state.get("stream")
        if stream is not None:
            stream.close()
        return _write_refused(out_dir, stem, kind, args, f"{type(e).__name__}: {e}",
                              {"type": type(e).__name__, "message": str(e),
                               "traceback_tail": traceback.format_exc()[-4000:]})
    except Exception as e:
        outcome, reason = C.FAILED, f"{type(e).__name__}: {e}"[:2000]
        error = {"type": type(e).__name__, "message": str(e)[:2000], "traceback_tail": traceback.format_exc()[-4000:]}
        stream = state.get("stream")
        if stream is None:                          # a FAILED step always has its journal
            return _write_refused(out_dir, stem, kind, args,
                                  f"no evidence stream existed when the step failed: {reason}", error)
        stream.close()
        # the .part is listed exactly when the journal has a line (s1_contract.OPTIONAL_PART_WHEN_JOURNAL)
        state["files"] = [stream.journal_path] + ([stream.part_path] if stream.n_batches > 0 else [])
    marker = {"format": C.MARKER_FORMAT, "step": stem, "kind": kind, "outcome": outcome, "args": args,
              "files": file_hashes(state["files"]), "reason": reason, "error": error,
              "settings_readback": state["settings_readback"], "timing": state["timing"]}
    try:
        write_marker(out_dir, stem, marker)
    except (Refused, OSError) as e:                 # a marker that cannot be written is an integrity failure
        return _write_refused(out_dir, stem, kind, args, f"marker not written: {type(e).__name__}: {e}",
                              {"type": type(e).__name__, "message": str(e),
                               "traceback_tail": traceback.format_exc()[-4000:]})
    return C.EXIT_OK
