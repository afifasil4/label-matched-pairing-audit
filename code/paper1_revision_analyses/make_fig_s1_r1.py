"""Fig. S1: learning curves of the twelve MobileNetV3 runs (protocol of the corrected analyses, section 10.5).

  python -I -B make_fig_s1_r1.py <figS1.csv of the table program> <its SHA-256> <new output folder>

Reads one file, csv/figS1.csv from the output of pc2_tables_r1.py: one row for each run and epoch, with training loss, validation AUROC
and the mark of the kept epoch. "matched" and "random" stand for label-matched and label-independent training.
Writes fig_s1_curves.pdf and RECORD.json (hashes, software, counts). It calculates no number and prints no value.
It stops, and writes nothing, if the file has another SHA-256, if it does not hold exactly twelve runs (two tasks, two training
rules, three seeds), if an epoch is missing or stands twice, if a value is not finite, or if the marked epoch of a run is not the
first one with the highest validation AUROC. Exit 0: done. 2: stopped.
"""
import csv
import hashlib
import io
import json
import math
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HEAD = ["training", "task", "seed", "epoch", "train_loss", "val_auroc", "kept", "source"]
COLUMNS = (("cbis_calcs", "matched", "Calcifications,\nlabel-matched"), ("cbis_calcs", "random", "Calcifications,\nlabel-independent"),
           ("cbis_masses", "matched", "Masses,\nlabel-matched"), ("cbis_masses", "random", "Masses,\nlabel-independent"))
SEEDS = {"2026": ("black", "-"), "2027": ("#555555", "--"), "2028": ("#888888", ":")}  # gray level and line style
ROWS = (("train_loss", "Training loss"), ("val_auroc", "Validation AUROC"))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
})


class Stop(Exception):
    """A reason that may be printed. It holds no result."""


def need(ok, text):
    if not ok:
        raise Stop(text)


def load(path, sha256):
    """{(task, training, seed): its epochs in order}."""
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest().upper() == sha256.upper(), "the file has another SHA-256")
    table = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    need(table.fieldnames == HEAD, "other columns")
    runs = {}
    for x in table:
        runs.setdefault((x["task"], x["training"], x["seed"]), []).append(
            {"epoch": int(x["epoch"]), "train_loss": float(x["train_loss"]), "val_auroc": float(x["val_auroc"]),
             "kept": x["kept"] == "1"})
    need(set(runs) == {(task, rule, seed) for task, rule, _ in COLUMNS for seed in SEEDS}, "not the twelve planned runs")
    for name, run in runs.items():
        epochs, scores = [x["epoch"] for x in run], [x["val_auroc"] for x in run]
        need(epochs == list(range(epochs[0], epochs[0] + len(run))), "an epoch is missing or stands twice: " + " ".join(name))
        need(all(math.isfinite(x["train_loss"]) and 0 <= x["val_auroc"] <= 1 for x in run), "a value is not usable: " + " ".join(name))
        need([x["kept"] for x in run] == [i == scores.index(max(scores)) for i in range(len(run))],
             "the marked epoch is not the first maximum: " + " ".join(name))
    return runs


def draw(runs, path):
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.5), sharex="col", sharey="row")
    for column, (task, rule, title) in enumerate(COLUMNS):
        for row, (value, label) in enumerate(ROWS):
            ax = axes[row][column]
            for seed, (color, style) in SEEDS.items():
                run = runs[task, rule, seed]
                ax.plot([x["epoch"] for x in run], [x[value] for x in run], color=color, ls=style, lw=0.9, zorder=2)
                kept = next(x for x in run if x["kept"])
                ax.plot(kept["epoch"], kept[value], marker="o", ms=4, mfc="white", mec=color, mew=0.9, lw=0, zorder=3)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            if row == 0:
                ax.set_title(title, fontsize=8)
            else:
                ax.set_xlabel("Epoch")
            if column == 0:
                ax.set_ylabel(label)
    fig.legend(handles=[Line2D([], [], color=c, ls=s, lw=0.9, label="Seed " + seed) for seed, (c, s) in SEEDS.items()] + [
        Line2D([], [], marker="o", mfc="white", mec="black", mew=0.9, ms=4, lw=0, label="Kept epoch")],
        loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.2, wspace=0.12, hspace=0.12)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def main(args):
    need(len(args) == 3, __doc__)
    source, out = Path(args[0]), Path(args[2])
    need(not out.exists(), "the output folder exists")
    runs = load(source, args[1])
    out.mkdir(parents=True)
    draw(runs, out / "fig_s1_curves.pdf")
    record = {"program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper(), "input_sha256": args[1].upper(),
              "figure_sha256": hashlib.sha256((out / "fig_s1_curves.pdf").read_bytes()).hexdigest().upper(),
              "runs": len(runs), "python": platform.python_version(), "matplotlib": matplotlib.__version__}
    (out / "RECORD.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("FIGURE OK: 12 runs drawn;", record["figure_sha256"], "fig_s1_curves.pdf")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Stop as stop:
        print("STOPPED:", stop)
        sys.exit(2)
