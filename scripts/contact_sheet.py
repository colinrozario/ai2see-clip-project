"""Render a contact sheet: the returned frame for every query, labelled with query ID,
video ID, timestamp and score, plus the query text.

    python scripts/contact_sheet.py --answers answers.json --queries queries.json --videos videos --out contact_sheet.jpg

Frames are re-decoded from the MP4 at the answer's timestamp (the frame whose PTS is closest),
so the sheet independently checks that `time_s` points at the intended picture.
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.video import list_videos  # noqa: E402

TILE_W, TILE_H, TEXT_H = 640, 360, 74


def frame_at(path: Path, t: float) -> tuple[np.ndarray, float]:
    """Decode the frame whose PTS is nearest to t seconds (relative to stream start)."""
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        start = s.start_time or 0
        tb = float(s.time_base)
        c.seek(int(max(0.0, t - 1.0) / tb) + start, stream=s, backward=True, any_frame=False)
        best, best_dt, best_t = None, 1e9, None
        for f in c.decode(s):
            ft = (f.pts - start) * tb
            dt = abs(ft - t)
            if dt < best_dt:
                best, best_dt, best_t = f.to_ndarray(format="bgr24"), dt, ft
            elif ft > t:
                break
    return best, best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", default="contact_sheet.jpg")
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args()

    answers = json.loads(Path(a.answers).read_text(encoding="utf-8"))
    texts = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))}
    videos = dict(list_videos(a.videos))
    tiles = []
    for ans in answers:
        canvas = np.full((TILE_H + TEXT_H, TILE_W, 3), 255, np.uint8)
        if ans.get("status") == "FOUND" and ans.get("video_id") in videos:
            img, ft = frame_at(videos[ans["video_id"]], float(ans["time_s"]))
            canvas[:TILE_H] = cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
            label = f"{ans['id']} | {ans['video_id']} @ {ans['time_s']:.2f}s | score {ans['score']:.3f}"
        else:
            label = f"{ans['id']} | {ans.get('status')}"
        cv2.rectangle(canvas, (0, 0), (TILE_W, 34), (0, 0, 0), -1)
        cv2.putText(canvas, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2, cv2.LINE_AA)
        for k, line in enumerate(textwrap.wrap(texts.get(ans["id"], ""), 70)[:3]):
            cv2.putText(canvas, line, (8, TILE_H + 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1,
                        cv2.LINE_AA)
        tiles.append(canvas)
    cols = min(a.cols, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {a.out} ({sheet.shape[1]}x{sheet.shape[0]}, {len(answers)} answers)")


if __name__ == "__main__":
    main()
