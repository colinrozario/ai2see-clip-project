"""`search` command: load a saved index, embed each query, return the single best frame."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from .action import action_bonus, is_action_query, view_motion
from .device import pick_device
from .model import Encoder
from .reject import OBJECT_TAU, main_object, object_evidence
from .temporal import allowed_mask, parse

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
        # "foreground" embeddings: each view minus its per-video temporal mean, re-normalized.
        # Fixed cameras => the mean is ~the static background; the residual keeps what changes
        # (people, vehicles). Computed at load time from the saved index (no extra indexing pass).
        self.resid = np.empty_like(self.emb)
        for s, e in self.segments.values():
            r = self.emb[s:e] - self.emb[s:e].mean(0, keepdims=True)
            self.resid[s:e] = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)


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


ACTION_WEIGHT = 1.0   # bonus of one score-std at p95 motion; grid in NOTES C2.3
ACTION_LAG_S = 0.5    # one sample at 2 fps (consecutive frames)


class Searcher:
    def __init__(self, index: Index, device="auto", agg="mean_full_max", smooth_s=1.0, resid=0.0, temporal=True,
                 action_weight=ACTION_WEIGHT, action_lag_s=ACTION_LAG_S, reject_tau=OBJECT_TAU, batch_text=True):
        self.index = index
        self.batch_text = batch_text  # cp4: one text-encoder call per request (False == cp3 behaviour)
        self._batch: dict[str, np.ndarray] | None = None  # this request's text embeddings; cleared after it
        self.reject_tau = reject_tau  # None disables NOT_FOUND (== cp2 behaviour)
        self.action_weight = action_weight  # 0 disables the action-aware term (== cp1 behaviour)
        self.action_lag = max(1, int(round(action_lag_s * index.fps)))
        self.temporal = temporal
        self.resid = resid
        m = index.manifest["model"]
        self.enc = Encoder(m["name"], m["pretrained"], pick_device(device))
        self.agg = agg
        self.window = max(1, int(round(smooth_s * index.fps)) | 1)  # odd window in frames

    def _encode(self, text: str) -> np.ndarray:
        q = self._batch.get(text) if self._batch else None
        return q if q is not None else self.enc.encode_query(text)

    def _texts_for(self, text: str) -> list[str]:
        """Every text a request will encode, known from parsing alone (no scores needed)."""
        tq = parse(text) if self.temporal else parse("")
        main_text = tq.main if tq.relation else text
        out = [clean_query(main_text)] + ([clean_query(e) for e in tq.entities] if tq.relation else [])
        if self.reject_tau is not None:
            phrase = main_object(clean_query(main_text))
            if phrase is not None:
                out.append(phrase)
        return list(dict.fromkeys(out))

    def view_sims(self, text: str) -> np.ndarray:
        q = self._encode(clean_query(text))
        sims = self.index.emb @ q  # [N, V]
        if self.resid:
            sims = sims + self.resid * (self.index.resid @ q)
        return sims

    def frame_scores(self, text: str) -> np.ndarray:
        return aggregate_views(self.view_sims(text), self.index.view_names, self.agg)

    def ranked(self, text: str) -> tuple[np.ndarray, list]:
        """Per-frame ranking score (-inf where a temporal constraint excludes the frame)."""
        tq = parse(text) if self.temporal else parse("")
        debug: list = []
        main_text = tq.main if tq.relation else text
        sims = self.view_sims(main_text)
        raw = aggregate_views(sims, self.index.view_names, self.agg)
        if self.action_weight > 0 and is_action_query(main_text):
            # Momentary action: reward change in the best-matching view and do not smooth,
            # since averaging with neighbours favours the static plateau around the action.
            motion = view_motion(self.index.emb, sims.argmax(1), self.index.segments, self.action_lag)
            rank = raw + action_bonus(raw, motion, self.index.segments, self.action_weight)
            debug.append(f"action query: weight {self.action_weight}, lag {self.action_lag} samples, no smoothing")
        else:
            rank = 0.5 * (raw + smooth(raw, self.index.segments, self.window))
        if tq.relation:
            ent = {e: smooth(self.frame_scores(e), self.index.segments, self.window) for e in tq.entities}
            mask = allowed_mask(tq, ent, self.index.segments, self.index.times, debug)
            debug.insert(0, f"main={tq.main!r} {tq.relation} {tq.entities}")
            if mask is not None:
                rank = np.where(mask, rank, -np.inf)
            else:
                debug.append("constraint not applicable; searched all frames")
        return rank, debug

    def evidence(self, text: str, i: int) -> tuple[float, str | None]:
        """Main-object test (clipsearch/reject.py): (evidence, phrase); +inf if there is no main object."""
        tq = parse(text) if self.temporal else parse("")
        phrase = main_object(clean_query(tq.main if tq.relation else text))
        if phrase is None:
            return float("inf"), None
        return object_evidence(self.index.emb[i], phrase, self._encode), phrase

    def answer(self, qid: str, text: str) -> dict:
        if not (text or "").strip():
            return {"id": qid, "status": "NOT_FOUND"}  # an empty request describes nothing to match
        if not self.batch_text:
            return self._answer(qid, text)
        texts = self._texts_for(text)
        self._batch = dict(zip(texts, self.enc.encode_queries(texts)))
        try:
            return self._answer(qid, text)
        finally:
            self._batch = None  # per request only: nothing is cached across requests

    def _answer(self, qid: str, text: str) -> dict:
        rank, debug = self.ranked(text)
        i = int(np.argmax(rank))
        self.last_debug = debug
        if self.reject_tau is not None:
            ev, phrase = self.evidence(text, i)
            debug.append(f"main object {phrase!r}: evidence {ev:.4f} (reject below {self.reject_tau})")
            if ev < self.reject_tau:
                return {"id": qid, "status": "NOT_FOUND"}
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
    searcher.enc.encode_query("warm-up")  # CUDA kernels / tokenizer warm-up, excluded from latency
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
          f"warm query latency median {1000 * np.median(lat):.1f} ms, max {1000 * max(lat):.1f} ms "
          f"(device {searcher.enc.device})")
    for a in answers:
        print(f"  {a['id']}: {a['status']}" + (f" {a['video_id']} @ {a['time_s']}s score={a['score']}" if a["status"] == "FOUND" else ""))
    return 0
