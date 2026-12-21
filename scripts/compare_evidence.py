"""Compare the same ranked evidence frames before and after the cp2 action-aware change.

    python scripts/compare_evidence.py --index index --queries queries.json --videos videos \
        --ids Q11,Q12,Q13 --out results/cp2/evidence_comparison.jpg [--labels experiments/dev_labels.json]

"before" = Searcher(action_weight=0), which is exactly the cp1 ranking; "after" = the cp2 default.
For every query the top-k moments of each configuration are collected, and every one of those
frames is scored under BOTH configurations, so the same frames can be compared directly:
    results/cp2/evidence_comparison.json   all queries: frame, before score/rank, after score/rank
    results/cp2/evidence_comparison.jpg    selected queries: before row and after row of frames;
                                           left = the query's best-matching view enlarged, right = full frame with it outlined.
Frame ranks are over all indexed frames (1 = the submitted answer). With --labels, tiles get a
green (inside a labelled window) or red border; labels are dev-only and never used by main.py.
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from clipsearch.search import Index, Searcher, load_queries  # noqa: E402
from clipsearch.video import list_videos  # noqa: E402
from clipsearch.views import view_boxes  # noqa: E402
from contact_sheet import frame_at  # noqa: E402
from ranked_evidence import top_moments  # noqa: E402

TW, TH, HEAD = 384, 216, 40


def frame_rank(rank: np.ndarray) -> np.ndarray:
    """1-based position of every frame in the descending order of `rank`."""
    pos = np.empty(len(rank), dtype=int)
    pos[np.argsort(-rank, kind="stable")] = np.arange(1, len(rank) + 1)
    return pos


def tile(img, box, lines, border):
    """Left: the best-matching view, enlarged (where the action is). Right: full frame, view outlined."""
    canvas = np.full((TH + HEAD, TW, 3), 255, np.uint8)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box if box is not None else (0, 0, w, h)
    crop = img[y0:y1, x0:x1]
    canvas[HEAD:, :TH] = cv2.resize(crop, (TH, TH), interpolation=cv2.INTER_AREA)
    full = img.copy()
    cv2.rectangle(full, (x0, y0), (x1 - 1, y1 - 1), (0, 230, 255), max(4, w // 200))
    fw = TW - TH - 4
    fh = int(fw * h / w)
    canvas[HEAD + 4:HEAD + 4 + fh, TH + 4:] = cv2.resize(full, (fw, fh), interpolation=cv2.INTER_AREA)
    for k, s in enumerate(lines):
        cv2.putText(canvas, s, (6, 16 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (20, 20, 20), 1, cv2.LINE_AA)
    if border is not None:
        cv2.rectangle(canvas, (0, HEAD), (TH - 1, TH + HEAD - 1), border, 5)
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--ids", default="", help="comma list of query ids to draw (default: action queries)")
    ap.add_argument("--out", required=True, help=".jpg path; the .json is written next to it")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    ix = Index(a.index)
    after = Searcher(ix, device=a.device)
    before = Searcher.__new__(Searcher)
    before.__dict__.update(after.__dict__)
    before.action_weight = 0.0  # cp1 ranking; shares the loaded encoder
    labels = json.loads(Path(a.labels).read_text()) if a.labels else {}
    videos = dict(list_videos(a.videos))
    sizes = {v["video_id"]: (v["width"], v["height"]) for v in ix.manifest["videos"]}
    queries = load_queries(a.queries)
    want = [s for s in a.ids.split(",") if s]

    report, rows = [], []
    for q in queries:
        rb, _ = before.ranked(q["text"])
        ra, dbg = after.ranked(q["text"])
        pb, pa = frame_rank(rb), frame_rank(ra)
        mb = top_moments(rb, ix.video_ids, ix.times, a.k, 2.0)
        ma = top_moments(ra, ix.video_ids, ix.times, a.k, 2.0)
        frames = list(dict.fromkeys(mb + ma))

        def rec(i):
            return {"video_id": str(ix.video_ids[i]), "time_s": float(ix.times[i]),
                    "before": {"score": round(float(rb[i]), 4), "rank": int(pb[i])},
                    "after": {"score": round(float(ra[i]), 4), "rank": int(pa[i])}}

        report.append({"id": q["id"], "text": q["text"], "action_query": any("action query" in d for d in dbg),
                       "before_top": [rec(i) for i in mb], "after_top": [rec(i) for i in ma],
                       "answer_changed": bool(mb[0] != ma[0])})
        if not (q["id"] in want or (not want and report[-1]["action_query"])):
            continue
        best_view = after.view_sims(q["text"]).argmax(1)
        for tag, ids in (("BEFORE", mb), ("AFTER", ma)):
            tiles = []
            for r, i in enumerate(ids):
                vid, t = str(ix.video_ids[i]), float(ix.times[i])
                img, _ = frame_at(videos[vid], t)
                boxes = view_boxes(*sizes[vid], ix.manifest["views"]["set"])
                box = boxes[int(best_view[i])][1]
                border = None
                if labels.get(q["id"]):
                    hit = any(vid == v and s <= t <= e for v, s, e in labels[q["id"]])
                    border = (40, 170, 40) if hit else (40, 40, 220)
                tiles.append(tile(img, box, [f"{q['id']} {tag} #{r + 1}  {vid} @ {t:g}s",
                                             f"before {rb[i]:.4f} (r{pb[i]})  after {ra[i]:.4f} (r{pa[i]})"],
                                  border))
            band = np.full((26, TW * a.k, 3), 235, np.uint8)
            cv2.putText(band, f"{tag}: " + textwrap.shorten(q["text"], 120), (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            while len(tiles) < a.k:
                tiles.append(np.full((TH + HEAD, TW, 3), 255, np.uint8))
            rows += [band, np.hstack(tiles)]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"k": a.k, "queries": report}, indent=1), encoding="utf-8")
    if rows:
        cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out.with_suffix('.json')} ({len(report)} queries, "
          f"{sum(r['answer_changed'] for r in report)} answers changed) and {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
