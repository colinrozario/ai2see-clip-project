"""Offline ablation: score index/search configs against hand-made dev labels.

Usage: python experiments/dev_eval.py index_dev/A index_dev/B ... [--agg max,full] [--smooth 1.0]
Reports per query: top-1 hit, the predicted moment, and the rank of the first correct frame.
Dev labels are used ONLY here, never by main.py.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.search import Index, Searcher, smooth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
labels = json.loads((ROOT / "experiments/dev_labels.json").read_text())
queries = json.loads((ROOT / "queries.json").read_text()) + json.loads((ROOT / "experiments/dev_queries.json").read_text())


def ok(vid, t, wins):
    return any(vid == v and a <= t <= b for v, a, b in wins)


ap = argparse.ArgumentParser()
ap.add_argument("indexes", nargs="+")
ap.add_argument("--agg", default="mean_full_max")
ap.add_argument("--smooth", default="1.0")
ap.add_argument("--resid", default="0")
ap.add_argument("--temporal", default="1")
ap.add_argument("--action", default="0", help="comma list of action weights (0 = cp1 behaviour)")
ap.add_argument("--lag", type=float, default=1.0, help="action lag in seconds")
ap.add_argument("--views", default=None, help="comma list of view-name prefixes to keep, e.g. full,s1")
ap.add_argument("--stride", type=int, default=1, help="keep every k-th indexed frame (emulates a lower fps)")
args = ap.parse_args()
for idx_dir in args.indexes:
    index = Index(idx_dir)
    if args.views:
        keepv = [i for i, n in enumerate(index.view_names) if n.split("_")[0] in args.views.split(",")]
        index.emb, index.resid = index.emb[:, keepv], index.resid[:, keepv]
        index.view_names = [index.view_names[i] for i in keepv]
    if args.stride > 1:  # emulate sparser sampling from the same index
        keep = np.concatenate([np.arange(a, b, args.stride) for a, b in index.segments.values()])
        index.emb, index.resid = index.emb[keep], index.resid[keep]
        index.video_ids, index.times = index.video_ids[keep], index.times[keep]
        index.fps = index.fps / args.stride
        index.segments, pos = {}, 0
        for v in dict.fromkeys(index.video_ids):
            n = int((index.video_ids == v).sum()); index.segments[v] = (pos, pos + n); pos += n
    s = None
    for agg in args.agg.split(","):
        for sm, rs, aw in [(float(x), float(y), float(z)) for x in args.smooth.split(",") for y in args.resid.split(",") for z in args.action.split(",")]:
            if s is None:
                s = Searcher(index, agg=agg, smooth_s=sm)
            s.resid = rs; s.temporal = args.temporal == '1'; s.action_weight = aw; s.action_lag = max(1, int(round(args.lag * index.fps))); s.agg, s.window = agg, max(1, int(round(sm * index.fps)) | 1)
            hits, rows, seps = 0, [], []
            for q in queries:
                a = s.answer(q["id"], q["text"])
                rank, _ = s.ranked(q["text"])
                order = np.argsort(-rank)
                first_ok = next(r for r, i in enumerate(order) if ok(index.video_ids[i], index.times[i], labels[q["id"]]))
                inside = np.array([ok(index.video_ids[i], index.times[i], labels[q["id"]]) for i in range(len(rank))])
                fin = np.isfinite(rank)
                r0 = np.where(fin, rank, np.nan)
                seps.append((np.nanmax(np.where(inside, r0, np.nan)) - (np.nanmax(np.where(~inside, r0, np.nan)) if (~inside & fin).any() else np.nanmin(r0))) / np.nanstd(r0))
                h = ok(a["video_id"], a["time_s"], labels[q["id"]])
                hits += h
                rows.append(f"{q['id']}:{'+' if h else '-'}{a['video_id']}@{a['time_s']:g}" + ("" if h else f"(r{first_ok})"))
            m = index.manifest
            print(f"{Path(idx_dir).name + (f'/k{args.stride}' if args.stride > 1 else '') + (f'/{args.views}' if args.views else ''):<22} agg={agg:<13} sm={sm} aw={aw} hits={hits}/{len(queries)} sep={np.mean(seps):+.2f} | " + " ".join(rows))
