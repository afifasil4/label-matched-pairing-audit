"""
Build an offline HTML sheet for adjudicating uncertain BUSI duplicate groups.

Reads the outputs of scripts/audit_busi_duplicates.py and shows, side by side:
  1. groups that contain both benign and malignant images (label conflicts);
  2. duplicate edges that are not near-identical on pixels (thumbnail corr < 0.95),
     and edges found only by the pixel scan;
  3. look-alike pairs in neither list (0.88 <= corr < 0.95) that are not already grouped.
     The audit's 2,000 random pairs reach 0.87 at most, so these are possible duplicates, not likely ones.
Near-identical listed pairs (corr >= 0.95) are accepted without review.

Writes results/busi_duplicate_audit/review_sheet.html. The reviewer's choices are saved in
the browser and exported as a CSV, which scripts/make_busi_grouped_split.py reads.

Usage (from breast_fusion/):
    python scripts/make_busi_review_sheet.py [--priority]
--priority writes only the benign-malignant look-alikes of part 3, to review_priority.html.
"""

import base64
import html
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import audit_busi_duplicates as audit  # noqa: E402

RAW = Path("data/raw/BUSI/Dataset_BUSI_with_GT")
AUDIT = Path("results/busi_duplicate_audit")
OUT = AUDIT / "review_sheet.html"
SURE = 0.95
NEAR_LOW = 0.88


def thumb_b64(fname, size=300):
    img = Image.open(RAW / fname.split(" ")[0] / fname).convert("L")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def figure(fname, split, label):
    return (f'<figure><img alt="{html.escape(fname)}" src="data:image/jpeg;base64,{thumb_b64(fname)}">'
            f'<figcaption><b>{html.escape(fname)}</b><br>{split} · {label}</figcaption></figure>')


def options(item_id, choices):
    return "".join(
        f'<label><input type="radio" name="{item_id}" value="{v}"> {txt}</label>' for v, txt in choices)


def main():
    df = pd.read_csv("data/splits/busi_splits.csv")
    split = dict(zip(df.filename, df.split))
    label = {f: ("malignant" if l else "benign") for f, l in zip(df.filename, df.label)}
    summary = json.load(open(AUDIT / "summary.json"))
    listed = pd.read_csv(AUDIT / "pawlowska_pairs_with_split.csv")
    scan = pd.read_csv(AUDIT / "pixel_scan_pairs.csv")

    items = []
    for i, comp in enumerate(summary["union"]["label_conflict_components"], 1):
        items.append({
            "id": f"conflict_{i}", "kind": "Label conflict", "files": comp,
            "question": "The same lesion appears under both labels. What should happen to this group?",
            "choices": [("exclude", "Exclude the whole group (default)"),
                        ("benign", "Keep; true label is benign"),
                        ("malignant", "Keep; true label is malignant"),
                        ("not_same", "These are not the same lesion")],
        })
    in647 = listed[listed.file_a.isin(split) & listed.file_b.isin(split)]
    uncertain = in647[in647.thumb_corr < SURE]
    scan_only = scan[~scan.in_pawlowska]
    edges = [(r.file_a, r.file_b, r.thumb_corr, "Pawłowska list, lower pixel similarity")
             for r in uncertain.itertuples()]
    edges += [(r.file_a, r.file_b, r.thumb_corr, "Pixel scan only (not in Pawłowska list)")
              for r in scan_only.itertuples()]
    for i, (a, b, c, src) in enumerate(edges, 1):
        items.append({
            "id": f"edge_{i}", "kind": f"{src}; thumbnail corr {c:.2f}", "files": [a, b],
            "question": "Are these the same lesion?",
            "choices": [("same_image", "Same image"),
                        ("same_lesion", "Same lesion, different frame or crop"),
                        ("different", "Different lesions"),
                        ("unsure", "Can't tell")],
        })

    # Look-alike pairs below the scan threshold that are not already in one group.
    # An unanswered pair of the same class is grouped; an unanswered benign-malignant pair is kept apart
    # (make_busi_grouped_split.py). So the advice in the question below holds only for benign-malignant pairs.
    known = [(r.file_a, r.file_b) for r in in647.itertuples()] + [(r.file_a, r.file_b) for r in scan.itertuples()]
    group = {}
    for comp in audit.components(known):
        for f in comp:
            group[f] = id(comp)
    files = sorted(split)
    mat = np.stack([audit.thumbnail(f) for f in files])
    sim = mat @ mat.T
    near = [(files[i], files[j], sim[i, j]) for i, j in itertools.combinations(range(len(files)), 2)
            if NEAR_LOW <= sim[i, j] < audit.SCAN_THRESHOLD
            and group.get(files[i], files[i]) != group.get(files[j], files[j])]
    for i, (a, b, c) in enumerate(sorted(near, key=lambda r: -r[2]), 1):
        items.append({
            "id": f"near_{i}", "kind": f"Look-alike, in neither list; thumbnail corr {c:.2f}", "files": [a, b],
            "question": "Are these the same lesion? (Leave unanswered if clearly different.)",
            "choices": [("same_image", "Same image"),
                        ("same_lesion", "Same lesion, different frame or crop"),
                        ("different", "Different lesions"),
                        ("unsure", "Can't tell")],
        })

    out = OUT
    if "--priority" in sys.argv:
        # Only benign-vs-malignant look-alikes: the one default (kept apart) that could hide leakage.
        items = [it for it in items if it["id"].startswith("near_")
                 and label[it["files"][0]] != label[it["files"][1]]]
        out = AUDIT / "review_priority.html"

    cards = []
    for it in items:
        figs = "".join(figure(f, split[f], label[f]) for f in it["files"])
        cards.append(
            f'<section class="card" data-id="{it["id"]}" data-files="{html.escape("|".join(it["files"]))}">'
            f'<h2>{it["id"]} <span>{html.escape(it["kind"])}</span></h2>'
            f'<div class="imgs">{figs}</div><p>{it["question"]}</p>'
            f'<div class="opts">{options(it["id"], it["choices"])}</div>'
            f'<input class="note" placeholder="Note (optional)"></section>')

    page = TEMPLATE.replace("{{N}}", str(len(items))).replace("{{CARDS}}", "\n".join(cards))
    out.write_text(page, encoding="utf-8")
    print(f"{len(items)} items -> {out}")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BUSI Duplicate Review</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#666; --card:#fff; --line:#ddd; --accent:#2a6f97; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161616; --fg:#eaeaea; --muted:#a0a0a0; --card:#202020; --line:#3a3a3a; --accent:#7fb8d8; }
}
body { background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0; padding:16px; }
main { max-width:1000px; margin:0 auto; }
header p { color:var(--muted); }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 16px; margin:16px 0; }
.card.done { border-left:4px solid var(--accent); }
h2 { font-size:16px; margin:0 0 8px; } h2 span { font-weight:normal; color:var(--muted); font-size:13px; }
.imgs { display:flex; flex-wrap:wrap; gap:12px; }
figure { margin:0; } figure img { max-width:300px; width:100%; border:1px solid var(--line); }
figcaption { font-size:13px; color:var(--muted); }
.opts label { display:block; margin:2px 0; }
.note { width:100%; box-sizing:border-box; margin-top:6px; padding:4px; background:var(--bg); color:var(--fg);
        border:1px solid var(--line); }
.bar { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); }
button { font:inherit; padding:6px 12px; }
</style></head><body><main>
<header>
<h1>BUSI duplicate review</h1>
<p>{{N}} items from the duplicate audit. Near-identical pairs are already accepted. For each item, pick an
answer, then export the CSV and send it back. Choices are kept in this browser while you work.</p>
<p>Label conflicts: the default is to exclude the group from the primary analysis. Only change it if you are
confident of the true label.</p>
</header>
<div class="bar"><button id="export">Export decisions (CSV)</button> <span id="count"></span></div>
{{CARDS}}
</main>
<script>
const KEY = "busi-review-v1";
function load() { try { return JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { return {}; } }
function save(s) { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) {} }
const state = load();
const cards = [...document.querySelectorAll(".card")];
function refresh() {
  let n = 0;
  cards.forEach(c => { const d = state[c.dataset.id]; const ok = d && d.choice; c.classList.toggle("done", !!ok); if (ok) n++; });
  document.getElementById("count").textContent = n + " of " + cards.length + " answered";
}
cards.forEach(c => {
  const id = c.dataset.id, s = state[id] || {};
  c.querySelectorAll("input[type=radio]").forEach(r => {
    if (r.value === s.choice) r.checked = true;
    r.addEventListener("change", () => { state[id] = { ...(state[id] || {}), choice: r.value }; save(state); refresh(); });
  });
  const note = c.querySelector(".note"); note.value = s.note || "";
  note.addEventListener("input", () => { state[id] = { ...(state[id] || {}), note: note.value }; save(state); });
});
document.getElementById("export").addEventListener("click", () => {
  const q = v => '"' + String(v || "").replace(/"/g, '""') + '"';
  const rows = [["item_id", "files", "choice", "note"]].concat(
    cards.map(c => { const s = state[c.dataset.id] || {}; return [c.dataset.id, c.dataset.files, s.choice, s.note]; }));
  const blob = new Blob([rows.map(r => r.map(q).join(",")).join("\\n")], { type: "text/csv" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "busi_review_decisions.csv"; a.click();
});
refresh();
</script></body></html>
"""

if __name__ == "__main__":
    main()
