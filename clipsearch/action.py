"""Action-aware re-scoring for queries that describe a momentary body action.

Single-frame image-text scores capture the *state* ("a person in blue at the chair behind the
snack table") but barely the *transition* ("getting up from the chair"). Every frame of a long
static plateau scores about the same, and temporal smoothing then favours the plateau over the
brief moment the question asks for (cp2 analysis of Q13, NOTES C2.2).

For a query containing an action verb, the per-frame score gets a bonus proportional to how much
the query's best-matching view has changed over the last `lag_s` seconds:

    motion[t] = 1 - cos(e[t, v*], e[t - lag, v*])     v* = argmax_v sim(q, e[t, v])
    score[t]  = raw[t] + weight * std_video(raw) * motion[t] / p95_video(motion)

- Backward-looking: a frame "shows" an action in progress if the matched region has departed
  from what it looked like a moment ago; a still plateau gets 0.
- Scale-free: the bonus is expressed in units of the query's own score spread within the video,
  so `weight` does not depend on the model or the query.
- Uses only the stored embeddings: no re-indexing, no video access at search time.
Queries without an action verb are scored exactly as before.
"""

from __future__ import annotations

import re

import numpy as np

# Momentary body actions / pose transitions. Continuous locomotion (walking, running, riding) is
# deliberately excluded: those queries describe long episodes where a frame-to-frame change bonus
# adds nothing and could pull the answer toward unrelated motion.
ACTION_VERBS = re.compile(
    r"\b("
    r"(get|gets|getting|got|stand|stands|standing|stood|sit|sits|sitting|sat|rise|rises|rising|rose)\s+(up|down)"
    r"|rising|reach\w*|bend\w*|bent|crouch\w*|kneel\w*|squat\w*|stoop\w*|lean(s|ing)?\s+(over|down|forward)"
    r"|pick\w*\s+up|put\w*\s+down|set\w*\s+down|lift(s|ing|ed)|grab\w*|hand(s|ing)\s+\w+|throw\w*|toss\w*|catch\w*"
    r"|wav(e|es|ing)|point(s|ing)|open(s|ing)|clos(e|es|ing)|push(es|ing)|pull(s|ing)|hug\w*|shak(e|es|ing)\s+hands"
    r"|fall(s|ing)|fell|jump\w*|turn(s|ing)\s+around|drop(s|ping)"
    r")\b",
    re.I,
)


def is_action_query(text: str) -> bool:
    return bool(ACTION_VERBS.search(text))


def view_motion(emb: np.ndarray, best_view: np.ndarray, segments: dict, lag: int) -> np.ndarray:
    """[N] change of each frame's best-matching view versus `lag` samples earlier (same video).

    emb: [N, V, D] L2-normalised; best_view: [N] view index per frame. The first `lag` frames
    of a video compare against the video's first frame.
    """
    n = emb.shape[0]
    out = np.zeros(n, dtype=np.float32)
    rows = np.arange(n)
    for s, e in segments.values():
        idx = rows[s:e]
        prev = np.maximum(idx - lag, s)
        v = best_view[s:e]
        out[s:e] = 1.0 - (emb[idx, v] * emb[prev, v]).sum(-1)
    return np.clip(out, 0.0, 2.0)


def action_bonus(raw: np.ndarray, motion: np.ndarray, segments: dict, weight: float) -> np.ndarray:
    """Scale-free bonus: weight * std(raw) * motion / p95(motion), per video."""
    bonus = np.zeros_like(raw)
    for s, e in segments.values():
        m = motion[s:e]
        p95 = float(np.percentile(m, 95)) if len(m) else 0.0
        if p95 <= 1e-9:
            continue
        bonus[s:e] = weight * float(raw[s:e].std()) * np.clip(m / p95, 0.0, 1.5)
    return bonus
