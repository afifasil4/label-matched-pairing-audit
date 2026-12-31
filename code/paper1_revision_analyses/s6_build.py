"""The partner lists ("maps"), the plan and the list of steps of the job S6, which made the stored-score analyses with the
corrected labels (Supplementary Tables S24 to S29).

The program that prepared and started the job used these functions; it is not in this package. Needed: the split files of the
study and the SHA-256 values of all files that the job reads. Nothing here writes a file, loads a model or reads a score. The
names of the tables, fixed maps and sources come from s6_sets.py, the rules of the maps from s1_maps.py. "S1" is the first
job of these analyses, with the original labels; the files with maps have the same names and layout as there."""
import io
import os

import numpy as np

import s1_maps as M
import s6_sets as sets

NUMBERS = range(1, M.K + 1)
PROGRAMS = ("scores_a.py", "scores_b.py", "scores_judge.py", "s1_cache.py", "s1_common.py", "s1_contract.py", "s1_models.py",
            "s1_maps.py", "s1_stats.py", "s6_sets.py", "s6_checks.py", "s7_first.py", "s7_second.py", "s7_results.py")
RUNNER = ("run_queue.py", "queue_recovery.py", "queue_validators.py", "proc_identity.py", "start.ps1")
FOLDERS = ("tables", "again", "direct", "path_b", "checks", "first", "second", "results")  # one for each kind of step
PARTS = [(task, part) for task in sets.TASKS for part in sets.BANKS + ("e5",)]
PLAN, ORDER = "inputs/plan.json", "checks/S6_CHECKS.json"
CHECKERS = ("s6_checks.py", "s6_sets.py", "s7_first.py", "scores_judge.py", "scores_b.py")  # the checks step records these files
MADE = {"fixed map": 168, "single scores": 4, "partner-only": 8, "late averaging": 8, "bypass": 10, "repeat": 204}
RESULTS = ("README.txt", "S7_STATUS.csv", "S7_RESULTS.csv", "S7_FOLDS.csv", "S7_MODELS.csv", "S7_PER_MAP.npz", "S7_COUNTS.json")
STEPS = 216


def use_tables(splits):
    """From now on s1_maps.py takes these test tables. Only the SHA-256 values in its list are replaced, in memory."""
    for name, sha256 in splits.items():
        M.SPLITS[name] = (M.SPLITS[name][0], sha256, M.SPLITS[name][2])


def full_maps(rows, bank):
    """The maps of a task with a full bank: L and rand (3 seeds x rows), S (3 x 500 x rows), R (500 x rows)."""
    L = np.stack([M.L_map(rows, bank, s) for s in M.SEEDS])
    rand = np.stack([M.rand_map(rows, bank, s) for s in M.SEEDS])
    R = np.stack([M.R_map(rows, bank, k) for k in NUMBERS])
    S = np.stack([np.stack([M.S_map(rows, s, k, own) for k in NUMBERS]) for s, own in zip(M.SEEDS, L)])
    for one in [*L, *rand, *R, *S.reshape(-1, rows.n)]:
        M.check_map(one, rows, bank.ids)
    for own, permuted in zip(L, S):
        for one in permuted:
            M.check_shuffle(one, own, bank)
    return {"L": L, "rand": rand, "S": S, "R": R}


def reduced_maps(rows, bank):
    """The maps of a task with the reduced BUSI banks: without three groups, without three images, without each of 44 groups."""
    def both(bank_id, allowed):
        return (np.stack([M.check_map(M.L_map(rows, bank, s, allowed), rows, allowed) for s in M.SEEDS]),
                np.stack([M.check_map(M.reduced_R_map(rows, bank, bank_id, k, allowed), rows, allowed) for k in NUMBERS]))

    found = {}
    for name, allowed in (("e5a", M.e5a_allowed(bank)), ("e5a3", M.e5a3_allowed(bank))):
        found[name + "_allowed"] = allowed
        found[name + "_L"], found[name + "_R"] = both(M.BANK_ID[name], allowed)
    folds = M.e5b_folds(bank)
    made = [both(100 + f, allowed) for f, _, allowed in folds]
    found["fold_removed"] = np.stack([~np.isin(bank.ids, allowed) for _, _, allowed in folds])
    found["fold_L"], found["fold_R"] = np.stack([L for L, _ in made]), np.stack([R for _, R in made])
    return found


def all_maps(root):
    """The content of S1's eight files with maps and masks, made from the test tables under ROOT: {file name: one array, or {name:
    array}}."""
    banks, found = {name: M.Bank(name, root) for name in sets.BANKS}, {}
    for task in sets.TASKS:
        rows = M.Rows(task, root)
        found["masks_%s.npy" % task] = np.stack([M.U_mask(rows, k) for k in NUMBERS])
        for name, bank in banks.items():
            found["maps_%s_%s.npz" % (task, name)] = full_maps(rows, bank)
        found["reduced_%s.npz" % task] = reduced_maps(rows, banks["busi_grouped"])
    return found


def content(made):
    """The bytes of a file with this array, or with these arrays."""
    buffer = io.BytesIO()
    if isinstance(made, dict):
        np.savez_compressed(buffer, **made)
    else:
        np.save(buffer, made, allow_pickle=False)
    return buffer.getvalue()


def one_map(name, full, small):
    """The map with a name of s6_sets.py, from the maps of its task and bank: for example L_2026, S_1, e5a_R_1 or fold12_L_2026."""
    *kind, number = name.split("_")
    place = M.SEEDS.index(int(number)) if int(number) in M.SEEDS else int(number) - 1
    if kind[0] == "S":  # the permuted maps of the seed 2026
        return full["S"][0, place]
    if kind[0] == "e5a":
        return small["e5a_" + kind[1]][place]
    if kind[0].startswith("fold"):
        return small["fold_L"][int(kind[0][4:]) - 1, place]
    return full[kind[0]][place]


def scoring_maps(made):
    """{name: maps x rows}: the 16 files that the scoring reads. MADE is what all_maps gave."""
    found = {}
    for task in sets.TASKS:
        small = made["reduced_%s.npz" % task]
        for bank in sets.BANKS:
            full = made["maps_%s_%s.npz" % (task, bank)]
            found["fixed_%s_%s" % (task, bank)] = np.stack([one_map(name, full, small) for name in sets.FIXED[bank]])
            found["lookup_%s_%s" % (task, bank)] = np.stack([one_map(name, full, small) for name in sets.LOOKED_UP])
        own = made["maps_%s_busi_grouped.npz" % task]["L"]
        for seed, one in zip(M.SEEDS, own):  # the partners of the bypass table of a seed: as in S1, the label-matched ones
            found["matched_%s_%d" % (task, seed)] = one[None, :]
        rows = np.arange(own.shape[1], dtype=np.int64)
        found["shifted_%s" % task] = np.stack([(rows + 7 * j) % M.N_BANK["busi_grouped"] for j in sets.SHIFTS])
    return found


def plan_of(root, files, splits, models, map_files, scoring):
    """The plan: what the programs of the job read. ROOT is the folder of the trainings.
      files      {path under ROOT: SHA-256}: code, test tables, normalisation values and test images of the study
      splits     {name of a table of the study: SHA-256}
      models     {folder of a model: {"model": {path, sha256}, "settings": {path, sha256} or None, "training_era": text}}
      map_files  {file name: {path, sha256}}: the eight files of all_maps, for the second statistics program
      scoring    {name: {path, sha256}}: the 16 files of scoring_maps"""
    tables = {}
    for name, t in sets.tables().items():
        maps = scoring["matched_%s_%d" % (t["task"], t["seed"])] if t["mode"] == "fv2_bypass" else None
        tables[name] = dict(t, **models[sets.model_folder(**t)], maps=maps, short_last_run=False)

    named = {name: list(places) for task in sets.TASKS for name, places in sets.named(task).items()}
    for name in named:  # .n: direct scores in the new layout. .h: in the original one, only reported
        maps = scoring["fixed_%s_%s" % (tables[name]["task"], tables[name]["bank"])]
        tables[name + ".n"] = dict(tables[name], maps=maps)
        tables[name + ".h"] = dict(tables[name], maps=maps, short_last_run=True)
    bypass, lookups = {}, {}
    for task in sets.TASKS:
        with_image, without = (sets.name_of(task, "busi_grouped", "fusion_v2", "aligned", sets.NAMED_SEED, mode)
                               for mode in ("fv2_bypass", "fv2_absent"))
        bypass[with_image] = without
        tables[with_image + ".n"] = dict(tables[with_image], maps=scoring["shifted_" + task])
        for bank in sets.BANKS:
            pair, (row, donor) = "%s_%s" % (task, bank), sets.single(task, bank, sets.NAMED_SEED)
            lookups[pair] = {"row": row, "bank": donor, "maps": scoring["lookup_" + pair], "of": [task, bank]}
            tables[pair + ".h"] = dict(tables[donor], maps=scoring["lookup_" + pair], short_last_run=True)
    return {"root": root, "files": files, "splits": splits, "map_files": map_files, "tables": tables, "named": named,
            "bypass": bypass, "lookups": lookups}


def steps_of(plan, plan_sha256, folder, programs):
    """The 216 steps of the job in FOLDER. PROGRAMS: {file name: SHA-256}. A step names its command, its outputs with the record last,
    what its record must say, and under "needs" the plan and the files of earlier steps. Inputs from outside the job are not listed."""
    steps, plan_path = [], os.path.join(folder, *PLAN.split("/"))

    def add(name, program, arguments, outputs, validator, expect, needs=(PLAN,)):
        steps.append({"name": name, "kind": "evaluation",
                      "cmd": ["python", "-I", "-B", os.path.join(folder, "programs", program), *arguments],
                      "marker": outputs[-1], "outputs": outputs, "needs": list(needs), "validator": validator, "expect": expect})

    def scores(what, table, place, *sample):
        add("%s: %s" % (what, table), "scores_a.py", [plan_path, plan_sha256, table, os.path.join(folder, place), *sample],
            ["%s/%s%s" % (place, table, end) for end in ((".runs.npz", ".json") if sample else (".npy", ".runs.npz", ".json"))],
            "s6_scores", {"table": table, "part": "sample" if sample else "whole", "plan_sha256": plan_sha256, "device": "cuda",
                          "program_sha256": programs["scores_a.py"], "checkpoint_sha256": plan["tables"][table]["model"]["sha256"]})

    stored = list(sets.tables())
    for table in stored:
        scores("scores", table, "tables")
        scores("repeat", table, "again", "sample")
    for table in plan["tables"]:
        if table not in stored:
            scores("direct scores", table, "direct")
    for table in sorted({one[side] for one in plan["lookups"].values() for side in ("row", "bank")}):
        add("path B: " + table, "scores_b.py", [plan_path, plan_sha256, table, os.path.join(folder, "path_b")],
            ["path_b/%s%s" % (table, end) for end in (".runs.npz", ".json")], "s6_path_b",
            {"table": table, "plan_sha256": plan_sha256, "model": plan["tables"][table]["model"]["sha256"]})

    add("checks", "s6_checks.py", [plan_path, plan_sha256, folder],
        ["path_b/lookup.npz", "checks/S6_CHECKS.csv", "checks/S6_COMPARED_DIRECTLY.csv", ORDER], "s6_checks",
        {"plan_sha256": plan_sha256, "program_sha256": {name: programs[name] for name in CHECKERS}, "made": MADE},
        [PLAN] + [rel for step in steps for rel in step["outputs"]])
    parts = []
    for which, program, own in (("first", "s7_first.py", ("s7_first.py", "s1_maps.py", "s1_stats.py")),
                                ("second", "s7_second.py", ("s7_second.py",))):
        for task, part in PARTS:
            outputs = ["%s/%s_%s%s" % (which, task, part, end) for end in (".npz", ".json")]
            add("%s program: %s, %s" % (which, task, part), program, [os.path.join(folder, *ORDER.split("/")), task, part,
                                                                      os.path.join(folder, which)], outputs, "s6_statistics",
                {"program": which, "task": task, "part": part, "K": M.K, "program_sha256": {name: programs[name] for name in own}}, [ORDER])
            parts += outputs
    add("results", "s7_results.py", [plan_path, plan_sha256, folder], ["results/" + name for name in RESULTS], "s7_results",
        {"plan_sha256": plan_sha256, "program_sha256": programs["s7_results.py"]}, [PLAN, ORDER] + parts)
    return steps


def list_problems(steps, start_files):
    """What is wrong with a run list as a whole. START_FILES: the files that are in the folder before the first step."""
    there, problems = set(start_files), []
    for step in steps:
        problems += ["%s: %s is not there in time" % (step["name"], rel) for rel in step["needs"] if rel not in there]
        problems += ["%s: %s is made twice" % (step["name"], rel) for rel in step["outputs"] if rel in there]
        if any(rel.count("/") != 1 or rel.split("/")[0] not in FOLDERS for rel in step["outputs"]):
            problems.append(step["name"] + ": an output lies in another folder")
        there.update(step["outputs"])
    if len(steps) != STEPS or len({step["name"] for step in steps}) != STEPS:
        problems.append("%d steps, not %d with different names" % (len(steps), STEPS))
    return problems
