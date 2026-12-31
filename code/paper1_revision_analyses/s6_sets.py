"""The lists of the job S6, the stored-score analyses with the corrected labels: its score tables, its sources, its planned
result sets, and the rule on failed checks (protocol S4, section 7.4).

Imported by s6_build.py, s6_checks.py and s7_results.py. The two statistics programs do not use it: they get their work from
the order file of s6_checks.py. Only names are here, and no result.

  table    the scores of one model output that are stored once: 84 tables
  source   what one AUROC with partners is calculated from: one table of pairs, or one or two tables with a score for each
           image (partner-only, late averaging): 84 sources. The outputs that do not depend on the partner are the
           controls: 18, three for each task and seed
  set      one planned result: 2,058 sets, with these numbers and Supplementary Tables:

  O3   permutation control (E3): the label-matched partners are permuted among the test cases             Table S26
  O4   outputs that do not use the partner                                                               Table S26
  O5   label agreement of the permuted maps                                                              Table S26
  O6   500 label-independent re-pairings (E4): A_L, A_R and D = A_L - A_R                                 Table S24
  O7   Monte Carlo errors of A_R and D
  O8   partial label matching with 500 re-pairings (E4)                                                  Table S25
  O9   BUSI bank without the three complete groups that hold unresolved similarity candidates (E5a)      Table S27
  O10  BUSI bank without the three candidate images only (E5a)                                           Table S27
  O11  each of the 44 groups of BUSI test images left out in turn (E5b)                                  Table S28

Table S29 holds the checks and the counts of the sets. E3, E4 and E5 are the analyses of the score-cache protocol, and "S1"
is the first job of these analyses, with the original labels. In other folders of this package, "O2" and "O3" mean other
analyses: partial label matching with 50 replicates, and the replication with BUS-BRA."""

TASKS = ("cbis_calcs", "cbis_masses")
BANKS = ("busi_grouped", "busbra")
SEEDS = (2026, 2027, 2028)
RULES = ("random", "aligned")  # the partners in the training: label-independent, or label-matched
OPINION = ("fv2_both", "fv2_nominal_mammo", "fv2_absent", "fv2_bypass")  # how the opinion fusion model is asked
FIELDS = ("task", "bank", "family", "training_rule", "seed", "mode")
PAIRS = ("fused_evid", "fused_softmax", "fv2_both", "fv2_nominal_mammo")  # the outputs with a score for every pair
FOLDS = range(1, 45)           # the 44 groups of the BUSI test images
NAMED_SEED = 2026              # the seed of the models that are compared with direct scores
FULL = ("L_2026", "rand_2026", "R_1", "R_2", "R_3", "R_4", "R_5", "S_1", "S_2")
FIXED = {"busbra": FULL,       # the fixed maps of S1, in S1's kinds: 9 maps, and 6 more with reduced BUSI banks
         "busi_grouped": FULL + ("e5a_L_2026", "e5a_R_1", "fold1_L_2026", "fold2_L_2026", "fold5_L_2026", "fold12_L_2026")}
NAMED = (("concat", "random", "fused_evid", "busi_grouped"), ("trusted_mv", "random", "fused_evid", "busi_grouped"),
         ("mnv3_concat_ce", "random", "fused_softmax", "busi_grouped"), ("fusion_v2", "aligned", "fv2_both", "busi_grouped"),
         ("fusion_v2", "aligned", "fv2_nominal_mammo", "busi_grouped"), ("concat", "random", "fused_evid", "busbra"))
LOOKED_UP = ("L_2026", "R_1")  # the maps on which partner-only and late averaging are compared
SHIFTS = range(5)              # the other partners of the bypass check: donor (r + 7j) mod B for row r
FAMILIES_E5 = ("concat", "trusted_mv", "late_avg", "partner_only")


def name_of(task, bank, family, training_rule, seed, mode):
    """The name of a table, as in S1: its fields, with an underscore between them."""
    return "_".join("none" if one is None else str(one) for one in (task, bank, family, training_rule, seed, mode))


def source_of(task, bank, family, training_rule, seed, mode):
    """The name of a source or a control, as in S1's list of results."""
    return "|".join(str(one) for one in (task, bank, family, training_rule, seed, mode))


def tables():
    """{name: its fields} of the 84 tables, in the order in which they are scored: the named seed comes first."""
    found = []
    for seed in SEEDS:
        for task in TASKS:
            for family, mode in (("concat", "fused_evid"), ("trusted_mv", "fused_evid"), ("mnv3_concat_ce", "fused_softmax")):
                found += [(task, "busi_grouped", family, rule, seed, mode) for rule in RULES]
            found += [(task, "busbra", "concat", rule, seed, "fused_evid") for rule in RULES]
            found += [(task, "busi_grouped", "fusion_v2", "aligned", seed, mode) for mode in OPINION]
            found.append((task, None, "standalone_m", None, seed, "standalone_m"))
        found += [(None, bank, "standalone_u", None, seed, "standalone_u") for bank in BANKS]
    return {name_of(*one): dict(zip(FIELDS, one)) for one in found}


def model_folder(task, bank, family, training_rule, seed, mode):
    """Where the model of a table lies in the folder of the trainings: the names of the list of the 108 trainings, and of the
    six ultrasound models, which were not trained again for the corrected labels (protocol S4, section 3)."""
    if family == "standalone_m":
        return "checkpoints/unimodal_s%d/%s" % (seed, task)
    if family == "standalone_u":
        return "checkpoints/p1r_%sunimodal_s%d/%s" % ("busbra_" if bank == "busbra" else "", seed, bank)
    if family == "fusion_v2":
        return "checkpoints/p1r_fusion_v2_s%d/%s+%s" % (seed, task, bank)
    group = "cnn_" if family == "mnv3_concat_ce" else "busbra_" if bank == "busbra" else ""
    return "checkpoints/p1r_%s%s_s%d/%s_%s+%s" % (group, training_rule, seed, family, task, bank)


def named(task):
    """{table: the names of its fixed maps} for the named models of a task."""
    return {name_of(task, bank, family, rule, NAMED_SEED, mode): FIXED[bank] for family, rule, mode, bank in NAMED}


def single(task, bank, seed):
    """The two tables of standalone models: (mammography, ultrasound)."""
    return (name_of(task, None, "standalone_m", None, seed, "standalone_m"), name_of(None, bank, "standalone_u", None, seed, "standalone_u"))


def sources():
    """{source: {role: table}}. Roles: pair (rows x donors), row (one score for each mammogram), bank (one for each donor)."""
    found = {source_of(**t): {"pair": name} for name, t in tables().items() if t["mode"] in PAIRS}
    for task in TASKS:
        for bank in BANKS:
            for seed in SEEDS:
                row, donor = single(task, bank, seed)
                found[source_of(task, bank, "late_avg", None, seed, "late_avg")] = {"row": row, "bank": donor}
                found[source_of(task, bank, "partner_only", None, seed, "partner_only")] = {"bank": donor}
    return found


def controls():
    """{control: table}: the rows of O4. As in S1, all of them stand under the BUSI bank."""
    return {source_of(t["task"], "busi_grouped", t["family"], t["training_rule"], t["seed"], t["mode"]): name
            for name, t in tables().items() if t["mode"] in ("standalone_m", "fv2_absent", "fv2_bypass")}


def reduced():
    """The sources that are also calculated with the reduced BUSI banks (E5)."""
    return [one for one in sources() if one.split("|")[1] == "busi_grouped" and one.split("|")[2] in FAMILIES_E5]


def sets_of(source):
    """The planned result sets of one source, without a check of its status."""
    found = [number + "|" + source for number in ("O3", "O6", "O7", "O8")]
    if source in reduced():
        found += ["O9|" + source, "O10|" + source] + ["O11|%s|fold%d" % (source, f) for f in FOLDS] + ["O11|%s|summary" % source]
    return found


def map_sets():
    """The 12 sets of O5. They describe the permuted maps and need no score."""
    return ["O5|%s|%s|maps|None|%d|label_agreement" % (task, bank, seed) for task in TASKS for bank in BANKS for seed in SEEDS]


def planned():
    """{set: the source or control that it needs, or None} for all 2,058 planned sets."""
    found = {one: source for source in sources() for one in sets_of(source)}
    found.update({"O4|" + control: control for control in controls()})
    found.update({one: None for one in map_sets()})
    return found


def part_of(one):
    """The step that calculates a set: (task, busi_grouped | busbra | e5)."""
    number, task, bank = one.split("|")[:3]
    return task, "e5" if number in ("O9", "O10", "O11") else bank


def withheld(failed):
    """{source or control: the failed checks that withhold it}, by protocol S4, section 7.4: always at all three seeds.
    FAILED holds (name of the check, kind, what was checked). What was checked is a table; for partner-only and late averaging
    it is (task, bank)."""
    all_tables, all_controls, found = tables(), controls(), {}
    reads = dict(sources(), **{control: {"row": table} for control, table in all_controls.items()})

    def same(one, other, but):
        return all(all_tables[one][k] == all_tables[other][k] for k in FIELDS if k not in but)

    for check, kind, what in failed:
        for one, used in reads.items():
            task, bank = one.split("|")[:2]
            if kind == "fixed map":  # every result of this type of model, output, task and bank, for both training rules
                hit = "pair" in used and same(used["pair"], what, ("seed", "training_rule"))
            elif kind in ("partner-only", "late averaging"):  # both of them, for this task and bank
                hit = "bank" in used and (task, bank) == tuple(what)
            elif kind == "bypass":  # the two control rows of the opinion fusion model for this task
                hit = one in all_controls and task == all_tables[what]["task"] and "|fusion_v2|" in one
            elif kind in ("repeat", "single scores"):  # every result that reads this table, and the same at the other two seeds
                hit = any(same(table, what, ("seed",)) for table in used.values())
            else:
                raise ValueError("no such kind of check: " + kind)
            if hit:
                found.setdefault(one, []).append(check)
    return found
