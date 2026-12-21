"""Offline ablation: score index/search configs against hand-made dev labels.

Usage: python dev/dev_eval.py index_dev/A index_dev/B ... [--agg max,full] [--smooth 1.0]
Reports per query: top-1 hit, the predicted moment, and the rank of the first correct frame.
Dev labels are used ONLY here, never by main.py.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.search import Index, Searcher, smooth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
labels = json.loads((ROOT / "dev/dev_labels.json").read_text())
queries = json.loads((ROOT / "queries.json").read_text()) + json.loads((ROOT / "dev/dev_queries.json").read_text())


def ok(vid, t, wins):
    return any(vid == v and a <= t <= b for v, a, b in wins)


ap = argparse.ArgumentParser()
ap.add_argument("indexes", nargs="+")
ap.add_argument("--agg", default="max")
ap.add_argument("--smooth", default="1.0")
args = ap.parse_args()
for idx_dir in args.indexes:
    index = Index(idx_dir)
    s = None
    for agg in args.agg.split(","):
        for sm in [float(x) for x in args.smooth.split(",")]:
            if s is None:
                s = Searcher(index, agg=agg, smooth_s=sm)
            s.agg, s.window = agg, max(1, int(round(sm * index.fps)) | 1)
            hits, rows = 0, []
            for q in queries:
                a = s.answer(q["id"], q["text"])
                raw = s.frame_scores(q["text"])
                rank = 0.5 * (raw + smooth(raw, index.segments, s.window))
                order = np.argsort(-rank)
                first_ok = next(r for r, i in enumerate(order) if ok(index.video_ids[i], index.times[i], labels[q["id"]]))
                h = ok(a["video_id"], a["time_s"], labels[q["id"]])
                hits += h
                rows.append(f"{q['id']}:{'+' if h else '-'}{a['video_id']}@{a['time_s']:g}" + ("" if h else f"(r{first_ok})"))
            m = index.manifest
            print(f"{Path(idx_dir).name:<22} agg={agg:<13} sm={sm} hits={hits}/{len(queries)} | " + " ".join(rows))
