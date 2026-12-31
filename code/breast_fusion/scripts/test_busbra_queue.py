"""
CPU-only failure-path tests for the engine in scripts/busbra_queue.py with mock commands in temporary folders (no
training, no GPU). Cases: protocol not frozen; full success and idempotent restart; subprocess failure stops the
queue; an unreadable completion marker stops it without rerunning; exit 0 with invalid outputs; a marker with the
wrong run identity; manifest drift (inputs, environment, commands); a rejected environment, an input-hashing error,
a malformed manifest, a validator that raises, a step that cannot be started, RUNNING written before work, and no
stale COMPLETE after a later failed invocation. Injected status-write failures (RUNNING, COMPLETE, INCOMPLETE,
NOT_STARTED; with and without an earlier COMPLETE) must never start work without a persisted RUNNING status and must
never return exit 0.

scripts/test_busbra_artifacts.py covers the real plan's validators with artifacts in the real format.

Usage (from breast_fusion/):  python scripts/test_busbra_queue.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import busbra_queue as Q  # noqa: E402

PY = sys.executable
results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


def write_cmd(path, obj):
    return [PY, "-c", f"import json,pathlib; p=pathlib.Path(r'{path}'); p.parent.mkdir(parents=True, exist_ok=True); "
                      f"p.write_text(json.dumps({obj!r}))"]


def steps_for(root, fail_second=False, bad_output=False):
    a, b = root / "out/a.json", root / "out/b.json"
    second = [PY, "-c", "import sys; sys.exit(7)"] if fail_second else \
        write_cmd(b, {"kind": "b", "seed": 1} if not bad_output else {"kind": "WRONG"})
    return [
        {"name": "step a", "marker": "out/a.json", "cmd": write_cmd(a, {"kind": "a", "seed": 1}),
         "validate": [Q.v_json("out/a.json", kind="a", seed=1)]},
        {"name": "step b", "marker": "out/b.json", "cmd": second,
         "validate": [Q.v_json("out/b.json", kind="b", seed=1)]},
    ]


def setup(frozen=True):
    root = Path(tempfile.mkdtemp())
    (root / "PROTO.md").write_text("# p\n\n" + ("**Status: FROZEN 2026-10-10**\n" if frozen else "**Status: DRAFT**\n"))
    (root / "input.txt").write_text("v1")
    return root


def go(root, steps, env=None, inputs_fn=None, runner=None):
    env = env or {"python": "x"}
    inputs_fn = inputs_fn or (lambda r: {"input.txt": Q.sha256_file(r / "input.txt")})
    kw = {"runner": runner} if runner else {}
    return Q.run_queue(root, steps, inputs_fn, lambda: env,
                       "PROTO.md", "manifest.json", "status.json", Q.Log(root / "log.txt"), **kw)


def status(root):
    return (Q.read_json(root / "status.json") or {}).get("status")


def main():
    r = setup(frozen=False)
    check("not frozen -> exit 3, nothing written", go(r, steps_for(r)) == 3 and not (r / "manifest.json").exists())

    r = setup()
    check("success -> exit 0, COMPLETE", go(r, steps_for(r)) == 0 and status(r) == "COMPLETE")
    mtime = (r / "out/a.json").stat().st_mtime_ns
    check("restart -> exit 0, steps skipped (outputs untouched)",
          go(r, steps_for(r)) == 0 and (r / "out/a.json").stat().st_mtime_ns == mtime)

    r = setup()
    check("subprocess failure -> exit 1, INCOMPLETE", go(r, steps_for(r, fail_second=True)) == 1
          and status(r) == "INCOMPLETE")
    check("failure leaves no false completion", not (r / "out/b.json").exists())

    r = setup()
    (r / "out").mkdir()
    (r / "out/a.json").write_text('{"kind": "a", "se')  # truncated marker
    rc = go(r, steps_for(r))
    check("unreadable marker -> exit 1 without rerunning the step",
          rc == 1 and (r / "out/a.json").read_text() == '{"kind": "a", "se' and not (r / "out/b.json").exists())

    r = setup()
    check("exit 0 but invalid outputs -> exit 1", go(r, steps_for(r, bad_output=True)) == 1 and status(r) == "INCOMPLETE")

    r = setup()
    (r / "out").mkdir()
    (r / "out/a.json").write_text(json.dumps({"kind": "a", "seed": 2}))  # wrong run identity
    check("marker with wrong identity -> exit 1", go(r, steps_for(r)) == 1)

    r = setup()
    go(r, steps_for(r))
    (r / "input.txt").write_text("v2")
    check("input drift -> exit 2", go(r, steps_for(r)) == 2)
    (r / "input.txt").write_text("v1")
    check("environment drift -> exit 2", go(r, steps_for(r), env={"python": "y"}) == 2)
    s = steps_for(r)
    s[0]["cmd"] = s[0]["cmd"] + ["--extra"]
    check("command drift -> exit 2", go(r, s) == 2)
    check("manifest never overwritten by a drifting restart",
          Q.read_json(r / "manifest.json")["inputs_sha256"]["input.txt"] == Q.sha256_file(r / "input.txt"))

    # Operational failures are recorded; nothing else is touched.
    r = setup()
    rc = go(r, steps_for(r), env={"python": "x", "error": "No module named 'timm'"})
    check("environment error -> exit 1, INCOMPLETE, no manifest, no outputs",
          rc == 1 and status(r) == "INCOMPLETE" and not (r / "manifest.json").exists() and not (r / "out").exists())

    r = setup()

    def broken_inputs(_):
        raise FileNotFoundError("checkpoints/unimodal_s2026/cbis_calcs/best_model.pt")
    rc = go(r, steps_for(r), inputs_fn=broken_inputs)
    check("input-hashing error -> exit 1, INCOMPLETE, no manifest",
          rc == 1 and status(r) == "INCOMPLETE" and not (r / "manifest.json").exists())

    r = setup()
    (r / "manifest.json").write_text('["not", "a", "manifest"]')
    rc = go(r, steps_for(r))
    check("malformed manifest -> exit 2, STOPPED, manifest bytes unchanged",
          rc == 2 and status(r) == "STOPPED" and (r / "manifest.json").read_text() == '["not", "a", "manifest"]')

    r = setup()
    (r / "out").mkdir()
    (r / "out/a.json").write_text(json.dumps({"kind": "a", "seed": 1}))

    def raising_validator(_):
        raise OSError("disk read error")
    s = steps_for(r)
    s[0]["validate"] = [raising_validator]
    rc = go(r, s)
    check("validator that raises -> exit 1, marker kept, later steps not run",
          rc == 1 and status(r) == "INCOMPLETE" and (r / "out/a.json").exists() and not (r / "out/b.json").exists())

    r = setup()
    s = steps_for(r)
    s[1]["cmd"] = [str(r / "no_such_program.exe")]
    rc = go(r, s)
    check("step that cannot be started -> exit 1, INCOMPLETE", rc == 1 and status(r) == "INCOMPLETE")

    r = setup()
    seen = []

    def spying_runner(cmd, **kw):
        seen.append(status(r))
        return Q.subprocess.run(cmd, **kw)
    rc = go(r, steps_for(r), runner=spying_runner)
    check("RUNNING is recorded while steps run, COMPLETE after", rc == 0 and seen == ["RUNNING", "RUNNING"]
          and status(r) == "COMPLETE")
    (r / "input.txt").write_text("v2")
    check("no stale COMPLETE after a drifting restart", go(r, steps_for(r)) == 2 and status(r) == "STOPPED")
    (r / "input.txt").write_text("v1")
    (r / "PROTO.md").write_text("# p\n\n**Status: DRAFT**\n")
    check("no stale COMPLETE after a not-frozen invocation", go(r, steps_for(r)) == 3 and status(r) == "NOT_STARTED")

    # A status that cannot be persisted stops the queue and never yields exit 0.
    def with_status_failure(fail_states, fn):
        real = Q.atomic_json

        def fake(path, obj):
            if Path(path).name == "status.json" and obj.get("status") in fail_states:
                raise OSError("injected status-write failure")
            return real(path, obj)
        Q.atomic_json = fake
        try:
            return fn()
        finally:
            Q.atomic_json = real

    r = setup()
    rc = with_status_failure({"RUNNING"}, lambda: go(r, steps_for(r)))
    check("RUNNING cannot be written -> exit 1, nothing started (no manifest, no outputs)",
          rc == 1 and not (r / "manifest.json").exists() and not (r / "out").exists())

    r = setup()
    go(r, steps_for(r))
    manifest_before, mtime = (r / "manifest.json").read_bytes(), (r / "out/a.json").stat().st_mtime_ns
    rc = with_status_failure({"RUNNING"}, lambda: go(r, steps_for(r)))
    check("earlier COMPLETE + RUNNING cannot be written -> exit 1, COMPLETE removed, outputs and manifest untouched",
          rc == 1 and status(r) != "COMPLETE" and (r / "manifest.json").read_bytes() == manifest_before
          and (r / "out/a.json").stat().st_mtime_ns == mtime)

    r = setup()
    rc = with_status_failure({"COMPLETE"}, lambda: go(r, steps_for(r)))
    check("COMPLETE cannot be written -> exit 1, not 0", rc == 1 and status(r) != "COMPLETE")

    r = setup()
    go(r, steps_for(r))
    rc = with_status_failure({"COMPLETE"}, lambda: go(r, steps_for(r)))
    check("earlier COMPLETE + COMPLETE cannot be written on restart -> exit 1, status not COMPLETE",
          rc == 1 and status(r) == "RUNNING")

    r = setup()
    rc = with_status_failure({"INCOMPLETE"}, lambda: go(r, steps_for(r, fail_second=True)))
    check("INCOMPLETE cannot be written after a failed step -> still exit 1", rc == 1 and status(r) == "RUNNING")

    r = setup()
    go(r, steps_for(r))
    (r / "PROTO.md").write_text("# p\n\n**Status: DRAFT**\n")
    rc = with_status_failure({"NOT_STARTED"}, lambda: go(r, steps_for(r)))
    check("earlier COMPLETE + NOT_STARTED cannot be written -> exit 3, COMPLETE removed",
          rc == 3 and status(r) != "COMPLETE")

    n_fail = sum(1 for _, ok in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
