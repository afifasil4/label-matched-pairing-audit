"""The comparisons of two sets of scores, for the checks in Supplementary Table S29. Imported by s6_checks.py.

A score file is a <table>.runs.npz of scores_a.py or scores_b.py. Nothing is written or printed here. The limit, the
difference and the rule on order and ties are those of the score-cache protocol (section 8, "Criterion"). A score that is no
number always counts as above the limit."""
import numpy as np

LIMIT = 1e-6
COLUMNS = ("stream", "run", "position", "row", "donor", "added", "score")
ITEM = COLUMNS[:-1]      # what a line is, without its score


class NotAccepted(Exception):
    """A file that must not be compared, because it does not hold the right items."""


def lines_of(path):
    """{column: its values} of one score file, one value for each output of the model."""
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted(COLUMNS):
            raise NotAccepted("other columns: %s" % sorted(z.files))
        return {name: z[name] for name in COLUMNS}


def some(lines, runs):
    """The lines of these runs of the first stream only, in their order."""
    keep = np.isin(lines["run"], runs) & (lines["stream"] == 0)
    return {name: values[keep] for name, values in lines.items()}


def run_numbers(lines, items):
    """One number for each run. (Every stream counts its runs from 0, and it has fewer runs than items.)"""
    return lines["stream"] * items + lines["run"]


def table_of(lines, streams, items):
    """The scores as streams x items. Refused, unless every item has exactly one score and every run holds eight items. An added
    item is no score. So this finds a missing run, and also an added item that was kept as a score."""
    own = ~lines["added"]
    places = lines["stream"][own] * items + lines["position"][own]
    if not np.array_equal(np.sort(places), np.arange(streams * items)):
        raise NotAccepted("coverage: not exactly one score for each item")
    if (np.unique(run_numbers(lines, items), return_counts=True)[1] != 8).any():
        raise NotAccepted("a run does not hold eight items")
    table = np.empty(streams * items, np.float32)
    table[places] = lines["score"][own]
    return table.reshape(streams, items)


def same_items(one, other):
    """Do both files have the same row, donor and mark at the same place of the same run, on every line?"""
    return all(np.array_equal(one[name], other[name]) for name in ITEM)


def compare(new, old):
    """The differences in float64 of two sets of float32 scores."""
    if new.shape != old.shape or new.dtype != np.float32 or old.dtype != np.float32:
        raise NotAccepted("compared scores have %s %s and %s %s" % (new.shape, new.dtype, old.shape, old.dtype))
    far = np.abs(new.astype(np.float64) - old.astype(np.float64))
    return {"scores": int(far.size), "not equal": int(np.count_nonzero(new != old)),
            "above the limit": int(np.count_nonzero(~(far <= LIMIT))), "largest difference": float(far.max())}


def equal_bits(new, old):
    """The float32 bit patterns: here -0.0 and 0.0 are not equal."""
    return new.shape == old.shape and np.array_equal(new.astype("<f4").view("<u4"), old.astype("<f4").view("<u4"))


def ordering(labels, new, old):
    """Over all pairs of a malignant and a benign row: changed order, created ties and broken ties, on the float32 values."""
    ill, well = labels == 1, labels == 0
    new, old = new.astype(np.float64), old.astype(np.float64)
    now = np.sign(new[ill][:, None] - new[well][None, :])
    before = np.sign(old[ill][:, None] - old[well][None, :])
    return {"changed order": int(np.count_nonzero(now * before == -1)),
            "created ties": int(np.count_nonzero((now == 0) & (before != 0))),
            "broken ties": int(np.count_nonzero((now != 0) & (before == 0)))}


def on_one_map(labels, new, old):
    """The rule for one map: no difference above the limit, no changed order, no created tie and no broken tie."""
    found = dict(compare(new, old), **ordering(labels, new, old))
    found["holds"] = not any(found[name] for name in ("above the limit", "changed order", "created ties", "broken ties"))
    return found
