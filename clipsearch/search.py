"""`search` command: load a saved index, embed each query, return the single best frame."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from .device import pick_device
from .model import Encoder

LEAD_IN = re.compile(
    r"^\s*(please\s+)?(find|show( me)?|locate|search( for)?|look( for)?|identify|get|return|retrieve|"
    r"where (is|are)|when (is|does|do))\b[\s:,]*", re.I)


def clean_query(text: str) -> str:
    """Strip imperative lead-ins ('Find', 'Show') that carry no visual content."""
    t = LEAD_IN.sub("", text.strip()).strip().rstrip(".?!")
    return t or text.strip()


class Index:
    def __init__(self, index_dir):
        d = Path(index_dir)
        if not (d / "manifest.json").exists():
            raise FileNotFoundError(f"No manifest.json in {d}; run `python main.py index` first")
        self.manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        self.emb = np.load(d / "embeddings.npy").astype(np.float32)  # [N, V, D]
        self.frames = json.loads((d / "frames.json").read_text(encoding="utf-8"))
        self.video_ids = np.array([f["video_id"] for f in self.frames])
        self.times = np.array([f["time_s"] for f in self.frames], dtype=np.float64)
        self.view_names = self.manifest["views"]["names"]
        self.fps = self.manifest["sampling"]["fps"]
        # contiguous row ranges per video (frames are written video by video, in time order)
        self.segments: dict[str, tuple[int, int]] = {}
        for i, v in enumerate(self.video_ids):
            s, _ = self.segments.get(v, (i, i))
            self.segments[v] = (s, i + 1)


def aggregate_views(sims: np.ndarray, names: list[str], mode: str) -> np.ndarray:
    """[N, V] per-view cosine -> [N] per-frame score."""
    if mode == "full":
        return sims[:, names.index("full")]
    if mode == "max":
        return sims.max(1)
    if mode == "mean_full_max":
        return 0.5 * (sims[:, names.index("full")] + sims.max(1))
    raise ValueError(mode)


def smooth(scores: np.ndarray, segments: dict, window: int) -> np.ndarray:
    """Moving average within each video (never across video boundaries)."""
    if window <= 1:
        return scores
    out = scores.copy()
    k = np.ones(window) / window
    for s, e in segments.values():
        x = scores[s:e]
        pad = window // 2
        xp = np.pad(x, (pad, window - 1 - pad), mode="edge")
        out[s:e] = np.convolve(xp, k, mode="valid")
    return out


class Searcher:
    def __init__(self, index: Index, device="auto", agg="max", smooth_s=1.0):
        self.index = index
        m = index.manifest["model"]
        self.enc = Encoder(m["name"], m["pretrained"], pick_device(device))
        self.agg = agg
        self.window = max(1, int(round(smooth_s * index.fps)) | 1)  # odd window in frames

    def frame_scores(self, text: str) -> np.ndarray:
        q = self.enc.encode_query(clean_query(text))
        sims = self.index.emb @ q  # [N, V]
        return aggregate_views(sims, self.index.view_names, self.agg)

    def answer(self, qid: str, text: str) -> dict:
        raw = self.frame_scores(text)
        rank = 0.5 * (raw + smooth(raw, self.index.segments, self.window))
        i = int(np.argmax(rank))
        return {"id": qid, "status": "FOUND", "video_id": str(self.index.video_ids[i]),
                "time_s": round(float(self.index.times[i]), 2), "score": round(float(rank[i]), 4)}


def load_queries(path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("queries file must be a JSON array of {id, text}")
    return data


def run_search(args) -> int:
    t0 = time.perf_counter()
    index = Index(args.index)
    searcher = Searcher(index, device=args.device)
    t_load = time.perf_counter() - t0
    queries = load_queries(args.queries)
    answers, lat = [], []
    for q in queries:
        t = time.perf_counter()
        qid, text = q.get("id"), q.get("text") or ""
        try:
            answers.append(searcher.answer(qid, text))
        except Exception as e:  # one bad query must not drop the others
            answers.append({"id": qid, "status": "ERROR", "video_id": None, "time_s": None, "score": None,
                            "error": str(e)})
        lat.append(time.perf_counter() - t)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(answers, indent=2), encoding="utf-8")
    print(f"[search] {len(answers)} answers -> {args.out} | load {t_load:.2f}s | "
          f"query latency median {1000 * np.median(lat):.1f} ms (first {1000 * lat[0]:.1f} ms)")
    for a in answers:
        print(f"  {a['id']}: {a['status']} {a.get('video_id')} @ {a.get('time_s')}s score={a.get('score')}")
    return 0
