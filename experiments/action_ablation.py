"""Ablation of the cp2 action-aware term (NOTES C2.3). Dev labels are used only here.

    python experiments/action_ablation.py index_cp1_baseline

Variants, all from the same stored embeddings:
  baseline         cp1 ranking (raw + 1 s smoothing), action term off
  nosmooth_only    action queries: raw score, no smoothing, no bonus
  bonus_smoothed   action queries: bonus added, then the usual smoothing
  shipped          action queries: bonus, no smoothing (the cp2 default)
  global_motion    as shipped, but motion = max change over ALL views (not the query's view)
  all_queries      as shipped, but applied to every query (no action-verb gate)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.action import action_bonus, is_action_query, view_motion  # noqa: E402
from clipsearch.search import ACTION_LAG_S, ACTION_WEIGHT, Index, Searcher, aggregate_views, smooth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
labels = json.loads((ROOT / "experiments/dev_labels.json").read_text())
queries = json.loads((ROOT / "queries.json").read_text()) + json.loads((ROOT / "experiments/dev_queries.json").read_text())


def ok(v, t, wins):
    return any(v == a and s <= t <= e for a, s, e in wins)


ix = Index(sys.argv[1] if len(sys.argv) > 1 else "index")
S = Searcher(ix, action_weight=0.0)
lag = max(1, int(round(ACTION_LAG_S * ix.fps)))
segs = ix.segments
n, V = ix.emb.shape[:2]
# change of every view vs `lag` samples earlier, for the global-motion control
allv = np.stack([view_motion(ix.emb, np.full(n, v), segs, lag) for v in range(V)], 1).max(1)


def variant(name, text):
    sims = S.view_sims(text)
    raw = aggregate_views(sims, ix.view_names, S.agg)
    base = 0.5 * (raw + smooth(raw, segs, S.window))
    act = is_action_query(text) or name == "all_queries"
    if name == "baseline" or not act:
        return base
    m = allv if name == "global_motion" else view_motion(ix.emb, sims.argmax(1), segs, lag)
    b = action_bonus(raw, m, segs, ACTION_WEIGHT)
    if name == "nosmooth_only":
        return raw
    if name == "bonus_smoothed":
        r = raw + b
        return 0.5 * (r + smooth(r, segs, S.window))
    return raw + b  # shipped, global_motion, all_queries


names = ["baseline", "nosmooth_only", "bonus_smoothed", "shipped", "global_motion", "all_queries"]
print(f"weight {ACTION_WEIGHT}, lag {lag} samples; action queries: "
      f"{[q['id'] for q in queries if is_action_query(q['text'])]}")
for name in names:
    hits, cells = 0, []
    for q in queries:
        tq = q["text"]
        from clipsearch.temporal import parse
        p = parse(tq)
        if p.relation:  # temporal queries: defer to the full Searcher path (mask), action term per variant
            S.action_weight = 0.0 if name == "baseline" else ACTION_WEIGHT
            r, _ = S.ranked(tq); S.action_weight = 0.0
        else:
            r = variant(name, tq)
        i = int(np.argmax(r)); h = ok(ix.video_ids[i], ix.times[i], labels[q["id"]]); hits += h
        if q["id"] in ("Q05", "Q11", "Q12", "Q13") or (name == "all_queries" and not h):
            cells.append(f"{q['id']}:{'+' if h else '-'}{ix.video_ids[i]}@{ix.times[i]:g}")
    print(f"{name:<15} hits={hits}/{len(queries)} | " + " ".join(cells))
