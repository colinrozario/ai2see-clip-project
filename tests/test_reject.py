"""Tests for cp3 NOT_FOUND rejection (main-object test, NOTES C3.5). No model, index or footage needed.

    python -m pytest -q tests
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.reject import OBJECT_TAU, main_object, object_evidence  # noqa: E402
from clipsearch.search import Searcher  # noqa: E402


def test_main_object_extraction():
    # first noun phrase
    assert main_object("a cyclist riding across the wooden floor of the gym") == "cyclist"
    assert main_object("a red bicycle parked beside the pink bench in the waiting room") == "red bicycle"
    assert main_object("Rows of dark blue folding chairs set up on the gym floor") == "dark blue folding chairs"
    # generic person as subject -> what they wear / carry
    assert main_object("a person in the locker-lined hallway wearing a bright yellow motorcycle helmet") == \
        "bright yellow motorcycle helmet"
    # generic person with nothing worn or carried -> no main object -> never rejected
    assert main_object("someone in light blue reaching toward the drinks on the table") is None
    assert main_object("a man in a grey sweatshirt with his hands behind his back") is None  # body part


# A tiny fake index: 2 frames x 2 views x 3 dims; the text encoder maps phrases to fixed unit vectors.
VEC = {"red bicycle": [0.0, 0.0, 1.0], "white bus": [1.0, 0.0, 0.0]}


def _encode(text):
    for k, v in VEC.items():
        if k in text:
            return np.array(v)
    return np.array([0.0, 1.0, 0.0])


def _searcher(tau):
    emb = np.zeros((2, 2, 3), np.float32)
    emb[:, :, 0] = 1.0  # every view shows the white bus direction; nothing shows a red bicycle
    index = SimpleNamespace(emb=emb, view_names=["full", "s1_00"], fps=2.0, times=np.array([0.0, 0.5]),
                            video_ids=np.array(["V2", "V2"]), segments={"V2": (0, 2)})
    s = Searcher.__new__(Searcher)
    s.index, s.temporal, s.reject_tau = index, True, tau
    s.batch_text, s._batch = True, None
    calls = []  # one entry per text-encoder call
    s.enc = SimpleNamespace(encode_query=lambda t: (calls.append([t]), _encode(t))[1],
                            encode_queries=lambda ts: (calls.append(list(ts)), np.stack([_encode(t) for t in ts]))[1])
    s.calls = calls
    s.ranked = lambda text: (np.array([0.2, 0.1]), [])
    return s


def test_absent_object_is_not_found_with_exact_format():
    a = _searcher(OBJECT_TAU).answer("demo", "Find a red bicycle parked beside the pink bench.")
    assert a == {"id": "demo", "status": "NOT_FOUND"}


def test_present_object_keeps_found_format():
    a = _searcher(OBJECT_TAU).answer("demo", "Show a large white bus in the parking lot.")
    assert a["status"] == "FOUND" and set(a) == {"id", "status", "video_id", "time_s", "score"}
    assert (a["video_id"], a["time_s"]) == ("V2", 0.0)


def test_no_main_object_is_never_rejected_and_rejection_can_be_disabled():
    assert _searcher(OBJECT_TAU).answer("q", "someone reaching toward the drinks")["status"] == "FOUND"
    assert _searcher(None).answer("q", "Find a red bicycle parked beside the pink bench.")["status"] == "FOUND"


def test_object_evidence_is_max_over_views():
    views = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert object_evidence(views, "red bicycle", _encode) == 1.0


def test_clothing_is_a_detail_not_a_rejectable_object():
    # cp4: clothing colour is not resolvable in the views (NOTES C3.4), so it never drives NOT_FOUND
    assert main_object("Find a pedestrian wearing dark clothes near the gate") is None
    assert main_object("Show a woman in a long red coat") is None
    assert main_object("Show the dark-clothed person walking left") is None
    # accessories that can genuinely be absent remain testable objects
    assert main_object("Find a person wearing a bright yellow helmet") == "bright yellow helmet"
    assert main_object("Find a man carrying a green umbrella") == "green umbrella"


def test_batched_text_encoding_one_call_same_answer():
    # cp4 (NOTES C4.4): all of a request's texts go through the encoder in ONE call, nothing is
    # cached across requests, and answers equal the one-call-per-text path
    q = "Find a red bicycle parked beside the pink bench."
    for tau in (OBJECT_TAU, None):
        s = _searcher(tau)
        batched = s.answer("demo", q)
        assert len(s.calls) == 1 and s._batch is None
        s.batch_text = False
        assert s.answer("demo", q) == batched


def test_empty_request_is_not_found():
    s = _searcher(OBJECT_TAU)
    assert s.answer("demo", "   ") == {"id": "demo", "status": "NOT_FOUND"} and s.calls == []
