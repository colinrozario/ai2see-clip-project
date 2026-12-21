"""Candidate evidence signals for NOT_FOUND, measured on a query set (cp3, NOTES C3.3).

    python experiments/rejection_signals.py index --set calib     # D01-D10 + P01-P10 + N01-N12 (tuning)
    python experiments/rejection_signals.py index --set eval      # Q01-Q20 (held out; report only)

Prints one row per query: label (pos = evidence exists, neg = absent / wrong detail) and signals:
  top     final ranking score of the returned frame (what `score` reports)
  pmax    SigLIP sigmoid match probability of the best view of that frame, sigmoid(t*cos + b)
  z       (top - mean) / std of the ranking score over all frames of the collection
  cf      colour counterfactual margin at the returned frame: cos(query) - max cos(query with each
          colour word swapped for another colour); n/a if the query names no colour
  crank   worst rank (1 = best) of a named colour among 12 colours at that view; n/a if none
  wdrop   weakest-word evidence: min over content words w of cos(query) - cos(query without w),
          at the returned frame's best view (negative = the frame fits better WITHOUT that word)
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.search import Index, Searcher, clean_query  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "black", "grey", "brown", "silver"]
COL_RE = re.compile(r"\b(" + "|".join(COLOURS + ["gray", "light blue", "dark blue", "light-colored", "light"]) + r")\b", re.I)


def load(set_):
    q = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8-sig"))
    if set_ == "calib":
        return q("experiments/dev_queries.json") + q("experiments/calib_positives.json") + q("experiments/calib_negatives.json")
    if set_ == "events":
        return q("experiments/event_queries.json")
    if set_ == "dev":
        return q("experiments/dev_queries.json")
    return q("queries.json")


STOP = set("a an the of on in at to from with and or its his her their into onto near next by beside behind "
           "across past toward towards through over under is are as someone person people one small large".split())


def word_drops(text):
    out = []
    for w in re.findall(r"[A-Za-z][A-Za-z\-]*", text):
        if w.lower() not in STOP:
            out.append((w, re.sub(r"\s+", " ", re.sub(r"\b" + re.escape(w) + r"\b", "", text, count=1)).strip()))
    return out


def colour_swaps(text):
    out = []
    for m in re.finditer(r"\b(" + "|".join(COLOURS) + r")\b", text, re.I):
        for c in COLOURS:
            if c != m.group(1).lower():
                out.append(text[:m.start()] + c + text[m.end():])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--set", choices=["calib", "eval", "events", "dev"], default="calib")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    labels = json.loads((ROOT / "experiments/dev_labels.json").read_text())
    ix = Index(a.index); s = Searcher(ix); enc = s.enc
    rows = []
    for q in load(a.set):
        rank, _ = s.ranked(q["text"])
        i = int(np.argmax(rank)); fin = np.isfinite(rank)
        qv = enc.encode_query(clean_query(q["text"])); qv = qv / np.linalg.norm(qv)
        cos_v = ix.emb[i] @ qv
        v = int(cos_v.argmax())
        pmax = 1 / (1 + np.exp(-(enc.logit_scale * cos_v[v] + (enc.logit_bias or 0))))
        z = (rank[i] - rank[fin].mean()) / rank[fin].std()
        sw = colour_swaps(clean_query(q["text"]))
        cf = None
        if sw:
            E = np.stack([enc.encode_query(t) for t in sw]); E /= np.linalg.norm(E, axis=1, keepdims=True)
            cf = float(cos_v[v] - (ix.emb[i, v] @ E.T).max())
        crank = None
        for m in re.finditer(r"\b(" + "|".join(COLOURS) + r")\b", clean_query(q["text"]), re.I):
            t = clean_query(q["text"])
            E = np.stack([enc.encode_query(t[:m.start()] + c + t[m.end():]) for c in COLOURS])
            E /= np.linalg.norm(E, axis=1, keepdims=True)
            sc = ix.emb[i, v] @ E.T
            rk = int((sc > sc[COLOURS.index(m.group(1).lower())]).sum()) + 1
            crank = rk if crank is None else max(crank, rk)
        drops = []
        for w, t2 in word_drops(clean_query(q["text"])):
            e2 = enc.encode_query(t2); e2 = e2 / np.linalg.norm(e2)
            drops.append((float(cos_v[v] - ix.emb[i, v] @ e2), w))
        wd, ww = min(drops)
        lab = labels[q["id"]]
        hit = any(ix.video_ids[i] == vv and st <= ix.times[i] <= en for vv, st, en in lab)
        rows.append(dict(id=q["id"], label="pos" if lab else "neg", hit=hit, top=float(rank[i]), pmax=float(pmax),
                         z=float(z), cf=cf, crank=crank, wdrop=wd, wword=ww, at=f"{ix.video_ids[i]}@{ix.times[i]:g}"))
        r = rows[-1]
        print(f"{r['id']} {r['label']} {'hit ' if hit else '    '} top={r['top']:.4f} pmax={r['pmax']:.3f} z={r['z']:.2f} "
              f"cf={'n/a' if cf is None else f'{cf:+.4f}'} crank={crank} wdrop={wd:+.4f}({ww}) {r['at']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
