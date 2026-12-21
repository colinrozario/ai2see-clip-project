"""Before/after constraints for queries such as
"Show a pedestrian walking left ... after the bus and bicycle are gone".

Image-text encoders score a single frame and have no notion of order; worse, the reference
clause ("the bus and bicycle") pulls the match *towards* the frames the question wants to
exclude. So the query is split into:

  main clause      -> what to show           ("a pedestrian walking left across the foreground")
  relation         -> after | before
  reference clause -> entities that anchor time ("the bus", "bicycle")

Each reference entity is located as its most salient *episode* in each video: the contiguous
run of frames around its peak score whose smoothed score stays above
median + EPISODE_FRAC * (peak - median). "after X" keeps frames after the end of the last
reference episode ("after X arrives" uses the episode start instead); "before X" keeps frames
before the start of the first (or before the end, for "before X leaves"). Videos where a
reference entity is not clearly present are dropped for that query (the question presupposes
the reference events happen in the same clip). If nothing survives, the constraint is
ignored, so the parser can only narrow the search, never make it fail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

REL = re.compile(r"^(?P<main>.+?)[\s,;]+(?P<rel>after|before|once|until|prior to|following)\s+(?P<ref>.+)$", re.I)
# leading clause: "After bending down over a bag, show ..." / "Before the bus arrives, find ..."
LEAD_REL = re.compile(r"^(?P<rel>after|before|once|until|prior to|following)\s+(?P<ref>[^,;]+?)\s*[,;]\s*(?P<main>.+)$", re.I)
STATE_TAIL = re.compile(
    r"\s+(?:(?:is|are|has|have|had|was|were)\s+(?:been\s+)?(?:gone|left|passed|departed|disappeared|arrived|appeared|entered|come|shown up|"
    r"out of (?:view|frame|sight)|no longer (?:visible|there|in view))|(?:leaves|leave|passes|pass|disappears?|arrives?|appears?|enters?|exits?|drives? (?:off|away)))"
    r"\b.*$", re.I)
SPLIT = re.compile(r"\s*(?:,|\band\b|&|\bas well as\b)\s*", re.I)

EPISODE_FRAC = 0.3      # threshold between median and peak that delimits an episode
PRESENCE_FRAC = 0.35    # entity counts as present in a video if its peak beats the
                        # collection median by this fraction of the collection's dynamic range
MARGIN_S = 0.5          # gap kept after/before the reference episode


@dataclass
class TemporalQuery:
    main: str
    relation: str | None = None          # "after" | "before" | None
    entities: list[str] = field(default_factory=list)
    anchor: str = "end"                  # which edge of the reference episode: "start" | "end"


NO_ARTICLE = re.compile(r"^(?:a|an|the|some|any|this|that|someone|somebody|anyone|everyone|he|she|they|it|"
                        r"his|her|their|its|\w+ing)\b", re.I)


def _entity(e: str) -> str:
    """Normalise one reference entity into a phrase that can be scored against frames."""
    if re.match(r"^\w+ing\b", e, re.I):
        return f"a person {e}"           # gerund event of the subject: "bending over a bag"
    return e if NO_ARTICLE.match(e) else f"the {e}"   # "bus" -> "the bus"; "someone in blue" stays


def parse(text: str) -> TemporalQuery:
    t = text.strip().rstrip(".?!")
    m = LEAD_REL.match(t) or REL.match(t)
    if not m:
        return TemporalQuery(main=text)
    rel = m.group("rel").lower()
    relation = "before" if rel in ("before", "until", "prior to") else "after"
    ref_full = m.group("ref")
    ref = STATE_TAIL.sub("", ref_full).strip()
    # "after X arrives/appears/enters" anchors on the episode start; "after X is gone/leaves" on its
    # end. "before X" defaults to the start (before X shows up) unless X is said to leave.
    arriving = re.search(r"\b(arriv|appear|enter|show(s|ing)? up|come|comes)", ref_full[len(ref):], re.I)
    leaving = re.search(r"\b(gone|left|leav|pass|depart|disappear|exit|drive|no longer|out of)", ref_full[len(ref):], re.I)
    if relation == "after":
        anchor = "start" if arriving else "end"
    else:
        anchor = "end" if leaving else "start"
    ents = [e.strip() for e in SPLIT.split(ref) if e and e.strip()]
    # "the bus and bicycle" -> share the determiner: ["the bus", "the bicycle"]
    ents = [_entity(e) for e in ents]
    if not ents:
        return TemporalQuery(main=text)
    return TemporalQuery(main=m.group("main"), relation=relation, entities=ents, anchor=anchor)


def episode(scores: np.ndarray, thr: float) -> tuple[int, int]:
    """Indices [start, end] of the contiguous above-threshold run containing the peak."""
    p = int(np.argmax(scores))
    s = e = p
    while s > 0 and scores[s - 1] >= thr:
        s -= 1
    while e < len(scores) - 1 and scores[e + 1] >= thr:
        e += 1
    return s, e


def allowed_mask(tq: TemporalQuery, entity_scores: dict[str, np.ndarray], segments: dict, times: np.ndarray,
                 debug: list | None = None) -> np.ndarray | None:
    """Boolean mask over all frames, or None if the constraint cannot be applied."""
    if tq.relation is None:
        return None
    n = len(times)
    mask = np.zeros(n, dtype=bool)
    for vid, (a, b) in segments.items():
        bounds = []
        ok = True
        for ent, sc in entity_scores.items():
            coll_med, coll_peak = float(np.median(sc)), float(sc.max())
            x = sc[a:b]
            if x.max() < coll_med + PRESENCE_FRAC * (coll_peak - coll_med):
                ok = False  # reference entity not clearly in this video
                break
            med = float(np.median(x))
            s, e = episode(x, med + EPISODE_FRAC * (float(x.max()) - med))
            bounds.append((times[a + s], times[a + e]))
        if not ok:
            if debug is not None:
                debug.append(f"{vid}: reference not present")
            continue
        t = times[a:b]
        edge = [s if tq.anchor == "start" else e for s, e in bounds]
        if tq.relation == "after":
            cut = max(edge) + MARGIN_S
            mask[a:b] = t > cut
        else:
            cut = min(edge) - MARGIN_S
            mask[a:b] = t < cut
        if debug is not None:
            debug.append(f"{vid}: episodes {[(round(s, 1), round(e, 1)) for s, e in bounds]} -> {tq.relation} {cut:.1f}s")
    return mask if mask.any() else None
