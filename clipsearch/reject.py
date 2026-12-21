"""cp3: reject requests that have no matching evidence (status NOT_FOUND).

Shipped rule: MAIN-OBJECT TEST (NOTES C3.5).
  1. Extract the request's main object phrase with a small rule-based chunker: the first noun phrase,
     or, when the subject is a generic person ("a person", "someone", "a man"), the thing that
     person wears / carries / rides / pushes / holds ("... wearing a bright yellow motorcycle helmet"
     -> "bright yellow motorcycle helmet"). Requests about a generic person doing something have no
     main object and are never rejected.
  2. Take the frame retrieval would return and score the phrase alone against that frame's views:
     evidence = max over views of cos(view, phrase).
  3. NOT_FOUND if evidence < OBJECT_TAU.
Short noun phrases are what SigLIP is trained on, so the phrase score is far less affected by the
rest of a long request than the full-query score is. The test deliberately ignores small details
(colours of clothing, shoes, patterns), which the 256 px views cannot resolve (NOTES C3.4).

Earlier rule kept for the record, NOT used: weakest-word test (`weakest_word`), which failed on the
held-out queries (NOTES C3.3-C3.4).
"""

from __future__ import annotations

import re

import numpy as np

OBJECT_TAU = 0.105  # midpoint of the calibration gap: lowest genuine 0.109, highest rejected absent 0.100 (NOTES C3.5)
REJECT_TAU = -0.012  # weakest-word rule (not used; failed on held-out, NOTES C3.4)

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


# ---- main-object test (shipped) -------------------------------------------------------------

GENERIC = r"(?:person|people|someone|somebody|man|woman|men|women|pedestrian|individual|customer|figure|child|kid|boy|girl)"
# words that end the main noun phrase: prepositions, conjunctions and common verbs/participles
VERBS = (r"riding|walking|driving|bending|reaching|getting|sitting|standing|lying|leaning|hanging|carrying|holding|"
         r"wearing|pushing|pulling|crossing|moving|running|passing|shooting|playing|reading|crouched|parked|seated|"
         r"set|placed|stacked|clasped|going|coming|entering|leaving|looking|talking|waving|picking|putting|opening|"
         r"resting|down|up|far")
BREAK = (r"\b(?:on|in|at|beside|near|next|across|past|toward|towards|with|behind|between|through|over|under|along|"
         r"beyond|from|of|into|onto|by|against|while|above|that|who|which|as|and|is|are|" + VERBS + r")\b|,")
CARRY = r"\b(?:wearing|carrying|holding|riding|pushing|pulling|with)\s+"
QUANT = r"^(?:rows?|stacks?|piles?|groups?|pairs?|lines?|bunch|couple|set)\s+of\s+"
ART = r"^(?:a|an|the|some|two|three|its|his|her|their)\s+"
BODY = r"(?:\w+\s+)*(?:hands?|arms?|head|back|feet|foot|hair|face|legs?)"
# clothing is a detail, not an object that can be absent: its colour/type is not resolvable in the
# views (NOTES C3.4, C4.2); accessories such as helmets, hats and bags remain testable objects
CLOTHING = (r"(?:\w+[\s-]+)*(?:clothes|clothing|clothed|outfit|jacket|coat|shirt|t-shirt|top|hoodie|sweater|sweatshirt|"
            r"pants|trousers|jeans|shorts|skirt|dress|shoes|sneakers|boots|uniform|leggings|vest)")


def _noun_phrase(s: str) -> str:
    s = re.sub(ART, "", s.strip(" ,."), flags=re.I)
    s = re.sub(ART, "", re.sub(QUANT, "", s, flags=re.I), flags=re.I)
    return re.split(BREAK, s, maxsplit=1, flags=re.I)[0].strip(" ,.")


def main_object(text: str) -> str | None:
    """Main object phrase of a request (lead-ins and temporal clauses already removed), or None."""
    h = _noun_phrase(text)
    if not h or any(re.fullmatch(GENERIC, w, re.I) for w in h.split()):
        # generic person as subject: test what they wear / carry / ride / push / hold, else nothing
        m = re.search(CARRY + r"(.*)", text, re.I)
        h = (_noun_phrase(m.group(1)) or None) if m else None
    if h and (re.fullmatch(BODY, h, re.I) or re.fullmatch(CLOTHING, h, re.I)):
        return None  # body parts ("his hands") and clothing ("dark clothes") are details, not absent objects
    return h


def object_evidence(views: np.ndarray, phrase: str, encode) -> float:
    """max over views of cos(view, phrase); views [V, D] L2-normalised, encode(text) -> [D]."""
    e = encode(phrase)
    return float((views @ (e / max(float(np.linalg.norm(e)), 1e-12))).max())
