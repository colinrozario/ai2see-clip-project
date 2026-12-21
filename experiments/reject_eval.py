"""Evaluate NOT_FOUND rejection: baseline (no rejection) vs the main-object rule (NOTES C3.5-C3.6).

    python experiments/reject_eval.py index --set calib [--sweep]   # tuning set: D01-D10, P01-P18, N01-N18
    python experiments/reject_eval.py index --set eval  [--out f]   # held-out: Q01-Q20

A query is correct if (a) it has labelled evidence and the system returns FOUND inside a labelled
window, or (b) it has none (empty label) and the system returns NOT_FOUND. Dev labels are used only here.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from clipsearch.reject import OBJECT_TAU as TAU  # noqa: E402
from clipsearch.search import Index, Searcher  # noqa: E402
from rejection_signals import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("index")
ap.add_argument("--set", choices=["calib", "eval", "events", "dev"], default="calib")
ap.add_argument("--sweep", action="store_true")
ap.add_argument("--out", default=None)
a = ap.parse_args()
labels = json.loads((ROOT / "experiments/dev_labels.json").read_text())
ix = Index(a.index); s = Searcher(ix, reject_tau=None)
rows = []
for q in load(a.set):
    rank, _ = s.ranked(q["text"]); i = int(np.argmax(rank))
    ev, word = s.evidence(q["text"], i)
    lab = labels[q["id"]]
    hit = any(ix.video_ids[i] == v and t0 <= ix.times[i] <= t1 for v, t0, t1 in lab)
    rows.append(dict(id=q["id"], present=bool(lab), hit=hit, ev=ev, phrase=word,
                     frame=f"{ix.video_ids[i]}@{ix.times[i]:g}"))


def score(tau):
    """correct, false matches rejected, genuine (correctly located) matches lost, absent count."""
    c = fr = gl = 0
    for r in rows:
        rej = tau is not None and r["ev"] < tau
        if r["present"]:
            c += (r["hit"] and not rej); gl += (r["hit"] and rej)
        else:
            c += rej; fr += rej
    return c, fr, gl


n_abs = sum(not r["present"] for r in rows); n_hit = sum(r["hit"] for r in rows)
print(f"set={a.set}: {len(rows)} queries, {len(rows) - n_abs} with evidence ({n_hit} located by retrieval), {n_abs} absent")
for r in rows:
    rej = r["ev"] < TAU
    truth = "absent " if not r["present"] else ("present" if r["hit"] else "present(miss)")
    ok = (not r["present"] and rej) or (r["present"] and r["hit"] and not rej)
    print(f"  {r['id']} {truth:<14} object {str(r['phrase'])[:30]:<30} {r['ev']:.4f} -> {'NOT_FOUND' if rej else 'FOUND ' + r['frame']:<16} {'ok' if ok else 'WRONG'}")
for name, tau in (("baseline (no rejection)", None), (f"main-object tau={TAU}", TAU)):
    c, fr, gl = score(tau)
    print(f"{name:<28} correct {c}/{len(rows)} | false matches rejected {fr}/{n_abs} | genuine matches lost {gl}/{n_hit}")
if a.sweep:
    print("tau sweep: tau correct rejected lost")
    for tau in [0.08, 0.09, 0.095, 0.1, 0.105, 0.11, 0.115, 0.12, 0.125, 0.13, 0.14]:
        c, fr, gl = score(tau); print(f"  {tau:.3f} {c:>2} {fr:>2} {gl:>2}")
if a.out:
    Path(a.out).write_text(json.dumps({"rule": "main-object", "tau": TAU, "rows": [{**r, "ev": (None if r["ev"] == float("inf") else r["ev"])} for r in rows]}, indent=1))
