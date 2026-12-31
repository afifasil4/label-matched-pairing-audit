"""The checks that decide which of the stored-score results may be calculated (Supplementary Table S29).

  s6_checks.py <plan> <SHA-256 of the plan> <run folder>

It needs the plan (s6_build.py) and the finished score files of scores_a.py and scores_b.py. It compares them by the rules of
the protocol of the corrected analyses (S4), section 7.1, with scores_judge.py. "S1" is the first job of these analyses.
  fixed map        168  the stored table against the direct scores of another process, in the order of the map
  single scores      4  the score of every test mammogram and every ultrasound image: path A against path B (scores_b.py)
  partner-only       8  the lookup of path A (the function of s7_first.py) against the lookup of path B
  late averaging     8  the same
  bypass            10  the bypass path of the opinion fusion model with five other partner lists, and against the path without
                        ultrasound. As in S1, only the differences decide here. Order and ties are written down. The number above
                        the limit is the sum of the two comparisons, and the largest difference is the larger one
  repeat           204  sampled model runs in a new process, bit for bit
A failed check is written down and does not stop the job. The results that depend on it are left out of the order file (S4, 7.4). A
missing score, a wrong item or a file that is not the one of the plan stops the job.
The comparisons with the original layout are only reported.

New files: path_b/lookup.npz (written by scores_b.py), checks/S6_CHECKS.csv, checks/S6_COMPARED_DIRECTLY.csv, and at last
checks/S6_CHECKS.json. The last one is also the order file for the two statistics programs. This program prints numbers of checks,
and no score. Exit codes: 0 done, 2 stopped."""
import csv
import io
import json
import os
import subprocess
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I leaves this folder out
import s6_sets as sets  # noqa: E402
import s7_first as first  # noqa: E402
import scores_judge as judge  # noqa: E402

EIGHT = 8
MADE = {"fixed map": 168, "single scores": 4, "partner-only": 8, "late averaging": 8, "bypass": 10, "repeat": 204}
COUNTS = ("scores", "not equal", "above the limit", "largest difference", "changed order", "created ties", "broken ties")
HEADER = ("check", "kind", "decides") + sets.FIELDS + ("map",) + tuple(name.replace(" ", "_") for name in COUNTS) + ("result",)
LINES, FAILED, PASSED = [], [], {}


class Stop(Exception):
    """A reason that may be printed. It holds no score."""


def write_new(path, data):
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return first.sha(data)


def csv_bytes(header, rows):
    buffer = io.StringIO(newline="")
    w = csv.writer(buffer, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buffer.getvalue().encode("ascii")


def note(kind, fields, place, found, holds, what=None):
    """One comparison. WHAT is given when it decides: the table, or (task, bank). The rule on dependent results needs it."""
    name = "%s, %s, %s" % (kind, sets.name_of(**fields), place)
    if what is not None:
        PASSED.setdefault(kind, []).append(bool(holds))
        if not holds:
            FAILED.append((name, kind, what))
    result = "reported" if what is None else "passed" if holds else "failed"
    LINES.append((name, kind, "no" if what is None else "yes") + tuple("none" if fields[k] is None else fields[k] for k in sets.FIELDS)
                 + (place,) + tuple(found.get(k, "") for k in COUNTS) + (result,))


class Files:
    """The files of the finished steps in the run folder."""

    def __init__(self, root, plan, plan_sha256):
        self.root, self.plan, self.plan_sha256 = root, plan, plan_sha256

    def path(self, folder, name, end):
        return os.path.join(self.root, folder, name + end)

    def outputs(self, folder, name):
        """The record and all outputs of one scoring step. The record must name this table and this plan."""
        info = json.loads(first.read(self.path(folder, name, ".json")).decode("ascii"))
        if (info["table"], info["plan_sha256"]) != (name, self.plan_sha256):
            raise Stop("a scoring step belongs to another plan: %s, %s" % (folder, name))
        return info, judge.lines_of(self.path(folder, name, ".runs.npz"))

    def maps(self, name):
        """The maps of a table, from the file that the plan names."""
        item = self.plan["tables"][name]["maps"]
        return np.load(io.BytesIO(first.read(item["path"], item["sha256"])), allow_pickle=False)

    @staticmethod
    def items_are(name, lines, rows, donors):
        """Every output belongs to the row and the donor of its position. ROWS and DONORS: streams x items; -1 stands for none."""
        if not (np.array_equal(lines["row"], rows[lines["stream"], lines["position"]])
                and np.array_equal(lines["donor"], donors[lines["stream"], lines["position"]])):
            raise Stop("a score belongs to another item: " + name)

    def whole(self, name, mode):
        """A stored table: (its record, its scores, all outputs). It must hold exactly the outputs that were not added, each at the
        place of its row and donor."""
        info, lines = self.outputs("tables", name)
        table = np.load(io.BytesIO(first.read(self.path("tables", name, ".npy"), info["array_sha256"])), allow_pickle=False)
        n, B = (len(info[side]) if info[side] else None for side in ("row_keys", "donor_keys"))
        place, none = np.arange(table.size), np.full(table.size, -1)
        if mode in sets.PAIRS:
            shape, rows, donors = (n, B), place // B, place % B
        elif mode == "fv2_bypass":
            shape, rows, donors = (n,), place, self.maps(name)[0]
        else:
            shape, rows, donors = ((n,), place, none) if n else ((B,), none, place)
        if table.shape != shape or info["part"] != "whole":
            raise Stop("a table has another shape: " + name)
        if not judge.equal_bits(judge.table_of(lines, 1, table.size).ravel(), table.ravel()):
            raise Stop("a table does not hold the outputs of its own model runs: " + name)
        self.items_are(name, lines, rows[None, :], donors[None, :])
        return info, table, lines

    def on_maps(self, name, only_donors=False):
        """(The maps, the direct scores as maps x rows.) In the original layout the last run is short, and no item is added."""
        maps, (_, lines) = self.maps(name), self.outputs("direct", name)
        rows = np.full(maps.shape, -1) if only_donors else np.tile(np.arange(maps.shape[1]), (len(maps), 1))
        self.items_are(name, lines, rows, maps)
        if not self.plan["tables"][name]["short_last_run"]:
            return maps, judge.table_of(lines, *maps.shape)
        if lines["added"].any() or not np.array_equal(lines["stream"] * maps.shape[1] + lines["position"], np.arange(maps.size)):
            raise Stop("the scores of the original layout are not complete: " + name)
        return maps, lines["score"].reshape(maps.shape)


def repeats(files, name, fields, table, lines):
    """Rule V4 of the score-cache protocol (section 8): the sampled model runs of a new process against the same runs of the
    stored table, bit for bit. In a table of pairs only the cells of the sampled row decide; otherwise all scores of the three
    runs. The other outputs of these runs, which are cells of the rows beside it and added items, are compared too and only reported."""
    _, again = files.outputs("again", name)
    if table.ndim == 2:
        n, B = table.shape
        samples = {"row %d" % r: (r, sorted({(r * B + d) // EIGHT for d in range(B)})) for r in (0, n // 2, n - 1)}
    else:
        runs = int(lines["run"].max()) + 1
        samples = {"first, middle and last run": (None, sorted({0, runs // 2, runs - 1}))}
    if sorted({run for _, runs in samples.values() for run in runs}) != np.unique(again["run"]).tolist():
        raise Stop("the repeat does not hold the planned model runs: " + name)
    for place, (r, runs) in samples.items():
        new, old = judge.some(again, runs), judge.some(lines, runs)
        if len(new["run"]) != EIGHT * len(runs) or not judge.same_items(new, old):
            raise Stop("the repeat holds other items: " + name)
        decides = ~old["added"] if r is None else ~old["added"] & (old["row"] == r)
        for kind, these, what in (("repeat", decides, name), ("repeat, other outputs of the same runs", ~decides, None)):
            if these.any():
                one, other = new["score"][these], old["score"][these]
                note(kind, fields, place, judge.compare(one, other), judge.equal_bits(one, other), what)


def fixed_maps(files, name, fields, labels, table):
    """The stored table against the direct scores on each fixed map; and, only reported, against the original layout."""
    here = np.arange(len(table))
    for end, kind, what in ((".n", "fixed map", name), (".h", "fixed map, original layout", None)):
        maps, direct = files.on_maps(name + end)
        places = files.plan["named"][name]
        if len(places) != len(maps):
            raise Stop("the direct scores do not fit the plan: " + name + end)
        for place, donors, scores in zip(places, maps, direct):
            found = judge.on_one_map(labels, scores, table[here, donors])
            note(kind, fields, place, found, found["holds"], what)


def bypass(files, name, fields, labels, table, absent):
    """Rule V3 of the score-cache protocol (section 8): other partners do not change the bypass path, and it equals the path
    without ultrasound."""
    without = judge.compare(table, absent)
    _, direct = files.on_maps(name + ".n")
    if len(direct) != len(sets.SHIFTS):
        raise Stop("the direct scores do not fit the plan: " + name)
    for j, scores in zip(sets.SHIFTS, direct):
        found = judge.on_one_map(labels, scores, table)
        found["above the limit"] += without["above the limit"]
        found["largest difference"] = max(found["largest difference"], without["largest difference"])
        note("bypass", fields, "donor (r + %d) mod B, and no ultrasound" % (7 * j), found, found["above the limit"] == 0, name)


def single_scores(files, plan_path, stored, labels):
    """Partner-only and late averaging: one score for each image, scored and looked up by two separate programs. First every image
    is compared. A table that path B contradicts withholds every result that reads it, also the row of a standalone model. Then
    the two outputs are compared on two maps."""
    folder, fields_of = os.path.join(files.root, "path_b"), sets.tables()
    done = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "scores_b.py"), plan_path, files.plan_sha256, "lookup", folder],
                          stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        raise Stop("the lookup of path B ended with %d" % done.returncode)
    for name in sorted({item[role] for item in files.plan["lookups"].values() for role in ("row", "bank")}):
        mine, other = (json.loads(first.read(files.path(where, name, ".json")).decode("ascii")) for where in ("tables", "path_b"))
        if any(mine[k] != other[k] for k in ("row_keys", "donor_keys", "row_images", "donor_images")):
            raise Stop("path A and path B did not score the same images: " + name)
        own = np.array([key[2] for key in mine["row_keys"] or mine["donor_keys"]])  # the label of each image
        again = judge.table_of(judge.lines_of(files.path("path_b", name, ".runs.npz")), 1, len(own))[0]
        found = judge.on_one_map(own, again, stored[name])
        note("single scores", fields_of[name], "all images", found, found["holds"], name)
    b = np.load(io.BytesIO(first.read(os.path.join(folder, "lookup.npz"))), allow_pickle=False)
    for pair, item in files.plan["lookups"].items():
        task, bank = item["of"]
        row, partner = stored[item["row"]], stored[item["bank"]]
        maps, again = files.on_maps(pair + ".h", only_donors=True)  # a new score for every occurrence of an image
        ways = (("partner-only", "partner_only", "partner_only", first.lookup({"bank": partner}), again),
                ("late averaging", "late_averaging", "late_avg", first.lookup({"row": row, "bank": partner}), (row[None, :] + again) / np.float32(2)))
        for kind, member, family, score, occurrences in ways:
            fields = dict(zip(sets.FIELDS, (task, bank, family, None, sets.NAMED_SEED, family)))
            for m, place in enumerate(sets.LOOKED_UP):
                found = judge.on_one_map(labels[task], b["%s.%s" % (pair, member)][m], score(maps[m]))
                note(kind, fields, place, found, found["holds"], (task, bank))
                found = judge.on_one_map(labels[task], occurrences[m], score(maps[m]))
                note(kind + ", original layout", fields, place, found, found["holds"])


def coverage(named):
    """The list that protocol S4, section 7.1 ("What is compared"), asks for: for every source, how many of its maps were
    compared directly. The outputs of the 18 controls do not use the partner, so their last three fields are empty."""
    rows = []
    for source in sets.sources():
        task, bank, family, rule, seed, mode = source.split("|")
        small = source in sets.reduced()
        # L, R_k and S_k; for partial matching five mixtures of L with each R_k; and L and R_k of the 46 smaller banks
        used = 1 + (2 + 5) * 500 + (46 * (1 + 500) if small else 0)
        if int(seed) != sets.NAMED_SEED:
            places = ()
        elif family in ("late_avg", "partner_only"):
            places = sets.LOOKED_UP
        else:
            places = named.get(sets.name_of(task, bank, family, rule, seed, mode), ())
        inside = [p for p in places if p != "rand_2026" and (small or not p.startswith(("e5a", "fold")))]
        rows.append((source, len(places), "; ".join(places) or "none", len(inside), used, used - len(inside)))
    for control in sets.controls():
        direct = control.endswith("|%d|fv2_bypass" % sets.NAMED_SEED)
        places = ["donor (r + %d) mod B" % (7 * j) for j in sets.SHIFTS] if direct else []
        rows.append((control, len(places), "; ".join(places) or "none", "", "", ""))
    return rows


def main(plan_path, plan_sha256, root):
    plan = json.loads(first.read(plan_path, plan_sha256).decode("ascii"))
    files, out, fields = Files(root, plan, plan_sha256), os.path.join(root, "checks"), sets.tables()
    named = {name: places for task in sets.TASKS for name, places in sets.named(task).items()}
    if {name: tuple(places) for name, places in plan["named"].items()} != named:
        raise Stop("the plan has other named models or other fixed maps")

    labels, stored = {}, {}  # the labels are those that stand with the scores. The statistics read the test tables themselves
    for name, t in fields.items():
        info, stored[name], lines = files.whole(name, t["mode"])
        if t["task"]:
            seen = np.array([key[2] for key in info["row_keys"]])
            if not np.array_equal(labels.setdefault(t["task"], seen), seen):
                raise Stop("two tables hold other labels for the same test images: " + name)
        repeats(files, name, t, stored[name], lines)
    for name in named:
        fixed_maps(files, name, fields[name], labels[fields[name]["task"]], stored[name])
    for name, absent in plan["bypass"].items():
        bypass(files, name, fields[name], labels[fields[name]["task"]], stored[name], stored[absent])
    single_scores(files, plan_path, stored, labels)

    made = {kind: len(held) for kind, held in PASSED.items()}
    if made != MADE or len({line[0] for line in LINES}) != len(LINES):
        raise Stop("other checks were made than planned: %s" % made)
    left_out = sets.withheld(FAILED)
    allowed = {source: used for source, used in sets.sources().items() if source not in left_out}
    controls = {control: table for control, table in sets.controls().items() if control not in left_out}
    needed = sorted({name for used in allowed.values() for name in used.values()} | set(controls.values()))
    written = {
        "S6_CHECKS.csv": write_new(os.path.join(out, "S6_CHECKS.csv"), csv_bytes(HEADER, LINES)),
        "S6_COMPARED_DIRECTLY.csv": write_new(os.path.join(out, "S6_COMPARED_DIRECTLY.csv"), csv_bytes((
            "source", "maps_compared_directly", "their_names", "of_these_used_in_the_results", "maps_used_in_the_results",
            "used_and_not_compared_directly"), coverage(named)))}
    programs = {name: first.sha(first.read(os.path.join(HERE, name))) for name in (
        "s6_checks.py", "s6_sets.py", "s7_first.py", "scores_judge.py", "scores_b.py")}
    record = {"plan_sha256": plan_sha256, "program_sha256": programs, "files": written,
              "made": made, "passed": {kind: sum(held) for kind, held in PASSED.items()}, "failed": [name for name, _, _ in FAILED],
              "withheld": left_out, "only_reported": sum(line[2] == "no" for line in LINES),
              "root": plan["root"], "splits": plan["splits"], "maps": plan["map_files"],
              "tables": {name: {"path": files.path("tables", name, ".npy"),
                                "sha256": first.sha(first.read(files.path("tables", name, ".npy")))} for name in needed},
              "sources": allowed, "reduced": [one for one in sets.reduced() if one in allowed], "controls": controls}
    write_new(os.path.join(out, "S6_CHECKS.json"), json.dumps(record, indent=1, allow_nan=False).encode("ascii"))
    print("CHECKS: %d made, %d passed, %d failed; %d of %d sources and controls withheld" % (
        sum(made.values()), sum(record["passed"].values()), len(FAILED), len(left_out), len(sets.sources()) + len(sets.controls())))


if __name__ == "__main__":
    try:
        if len(sys.argv) != 4:
            raise Stop("usage: see the first lines of this file")
        main(*sys.argv[1:])
    except Exception as e:  # an unexpected text is left out, because it could hold a score or a name
        places = [(os.path.basename(f.filename), f.lineno) for f in traceback.extract_tb(e.__traceback__)]
        print("STOP %s: %s" % (type(e).__name__, e if isinstance(e, (Stop, first.Stop, judge.NotAccepted)) else places))
        sys.exit(2)
