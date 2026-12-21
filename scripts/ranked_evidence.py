"""Dump the top-k ranked evidence frames per query from a saved index.

    python scripts/ranked_evidence.py --index index --queries queries.json --out ranked.json [--k 5]

Uses the same Searcher.ranked() scores as `main.py search` (rank 1 == the submitted answer).
Neighbouring frames of the same moment are suppressed (min gap, default 2 s within a video),
so the k entries are k different candidate moments. Used to compare the same ranked evidence
before and after a pipeline change.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.search import Index, Searcher, load_queries  # noqa: E402


def top_moments(rank: np.ndarray, vids: np.ndarray, times: np.ndarray, k: int, gap: float) -> list[int]:
    picked: list[int] = []
    for i in np.argsort(-rank):
        if not np.isfinite(rank[i]):
            break
        if any(vids[j] == vids[i] and abs(times[j] - times[i]) < gap for j in picked):
            continue
        picked.append(int(i))
        if len(picked) == k:
            break
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gap", type=float, default=2.0, help="min seconds between two moments of one video")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    index = Index(a.index)
    s = Searcher(index, device=a.device)
    out = []
    for q in load_queries(a.queries):
        rank, debug = s.ranked(q["text"])
        ids = top_moments(rank, index.video_ids, index.times, a.k, a.gap)
        out.append({"id": q["id"], "text": q["text"], "debug": debug,
                    "ranked": [{"rank": r + 1, "video_id": str(index.video_ids[i]),
                                "time_s": round(float(index.times[i]), 2), "score": round(float(rank[i]), 4)}
                               for r, i in enumerate(ids)]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"index_model": index.manifest["model"], "k": a.k, "gap_s": a.gap,
                                       "queries": out}, indent=1), encoding="utf-8")
    print(f"wrote {a.out}: top-{a.k} moments for {len(out)} queries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
