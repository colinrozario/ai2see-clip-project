"""cp3: reject requests that have no matching evidence (status NOT_FOUND).

Rule ("weakest-word test"). Take the frame that retrieval would return, and the view of it that
best matches the request. For every content word w of the request, compare

    delta(w) = cos(view, request) - cos(view, request with w deleted)

If the frame really shows what w describes, deleting w makes the text fit the frame *worse*
(delta >= 0). If the frame fits *better* without w (delta < 0), w names something the frame does
not show: an absent object ("a cyclist" in an empty gym) or a wrong detail ("yellow" for a white
bus). The request is rejected when its weakest word is clearly unsupported:

    min_w delta(w) < REJECT_TAU   ->  NOT_FOUND

Why this signal: absolute similarity cannot separate absent from present requests (absent ones
score 0.08-0.18, genuine ones from 0.11), because a near-match still matches the scene and most
of the words. The weakest-word test asks about each detail separately, relative to the same frame,
so the scene and the request's length cancel out. Threshold and design were chosen on a separate
calibration set (D01-D10, P01-P10, N01-N12), never on the evaluation queries (NOTES C3.3).
"""

from __future__ import annotations

import re

import numpy as np

REJECT_TAU = -0.012  # midpoint of the calibration gap between genuine (>= -0.0114) and absent (<= -0.0127)
REJECT_DEFAULT = None  # rule failed on the held-out queries (NOTES C3.4): disabled until a better one is validated

STOP = set(
    "a an the of on in at to from with and or its his her their into onto near next by beside behind across past "
    "toward towards through over under is are as someone person people one small large".split()
)


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z\-]*", text) if w.lower() not in STOP]


def drop_word(text: str, word: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\b" + re.escape(word) + r"\b", "", text, count=1)).strip(" ,.")


def weakest_word(view_emb: np.ndarray, text: str, encode) -> tuple[float, str | None]:
    """(min_w delta(w), w) for one L2-normalised view embedding [D]; encode(text) -> [D] (any norm)."""

    def unit(t):
        v = encode(t)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    base = float(view_emb @ unit(text))
    worst, worst_w = np.inf, None
    for w in content_words(text):
        t2 = drop_word(text, w)
        if not t2:
            continue
        d = base - float(view_emb @ unit(t2))
        if d < worst:
            worst, worst_w = d, w
    return (float(worst), worst_w) if worst_w is not None else (0.0, None)
