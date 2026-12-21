"""Per-query comparison of two answer files against the dev labels (cp3: baseline vs rejection).

    python experiments/compare_results.py results/cp2_baseline/answers.json results/cp3/answers.json \
        --out results/cp3/comparison.md

Correct = FOUND inside a labelled window, or NOT_FOUND for a request with no evidence (empty label).
Dev labels are used only here, never by main.py.
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("before"); ap.add_argument("after"); ap.add_argument("--out", default=None)
ap.add_argument("--names", default="baseline,cp3", help="column names for before,after")
a = ap.parse_args()
NB, NA = a.names.split(",")
lab = json.loads((ROOT / "experiments/dev_labels.json").read_text())
texts = {q["id"]: q["text"] for q in json.loads((ROOT / "queries.json").read_text(encoding="utf-8-sig"))}
B = json.loads(Path(a.before).read_text()); A = json.loads(Path(a.after).read_text())


def show(r):
    return "NOT_FOUND" if r["status"] == "NOT_FOUND" else f"{r['video_id']} @ {r['time_s']:g}"


def correct(r):
    w = lab[r["id"]]
    if not w:
        return r["status"] == "NOT_FOUND"
    return r["status"] == "FOUND" and any(r["video_id"] == v and s <= r["time_s"] <= e for v, s, e in w)


lines = [f"| Q | request | truth | {NB} | correct | {NA} | correct | change |", "|---|---|---|---|---|---|---|---|"]
cnt = dict(b=0, a=0, rej=0, lost=0, fm_b=0, fm_a=0)
for b, x in zip(B, A):
    w = lab[b["id"]]
    truth = "absent" if not w else "; ".join(f"{v} {s:g}-{e:g}" for v, s, e in w)
    cb, ca = correct(b), correct(x)
    cnt["b"] += cb; cnt["a"] += ca
    if not w:
        cnt["fm_b"] += b["status"] == "FOUND"; cnt["fm_a"] += x["status"] == "FOUND"
        cnt["rej"] += b["status"] == "FOUND" and x["status"] == "NOT_FOUND"
    elif cb and not ca:
        cnt["lost"] += 1
    change = "" if show(b) == show(x) else ("false match rejected" if not w and cb != ca and ca else "genuine match lost" if cb and not ca
              else "wrong moment -> NOT_FOUND" if w and not cb and x["status"] == "NOT_FOUND" else "moved")
    lines.append(f"| {b['id']} | {texts[b['id']][:70]} | {truth} | {show(b)} | {'yes' if cb else 'no'} | {show(x)} | {'yes' if ca else 'no'} | {change} |")
n = len(B)
summary = (f"\n**Correct:** {NB} {cnt['b']}/{n}, {NA} {cnt['a']}/{n}. "
           f"**False matches** (FOUND on an absent request): {NB} {cnt['fm_b']}, {NA} {cnt['fm_a']} "
           f"({cnt['rej']} rejected). **Genuine matches lost:** {cnt['lost']}.\n")
text = "\n".join(lines) + "\n" + summary
print(text)
if a.out:
    Path(a.out).write_text(text, encoding="utf-8")
