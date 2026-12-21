"""Regression test for the cp2 investigated failure (Q13, NOTES C2.2): a momentary action.

    python -m pytest -q tests

Synthetic reproduction of what was measured in V4 for "a person in a blue shirt getting up from
the chair": the matching view scores a flat plateau while she sits (0-8.5 s), the same high value
at 9.0 s (still seated, leaning) and 9.5 s (rising), then drops once she stands. Only the rising
frames change the view's embedding. No model, index file or footage is needed: the Searcher gets
a fake index and fixed view similarities.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.action import action_bonus, is_action_query, view_motion  # noqa: E402
from clipsearch.search import Searcher  # noqa: E402

FPS = 2.0
T = np.arange(0, 13, 1 / FPS)  # 26 samples, 0.0 .. 12.5 s
RISE = (T >= 9.5) & (T <= 10.5)  # labelled "getting up" window
ACTION = "a person in a blue shirt getting up from the chair behind the snack table"
STATIC = "a person in a blue shirt behind the snack table"


def _raw_tile_scores():
    # values measured in the cp1 baseline (rounded): plateau, 9.0 ~= 9.5 peak, lower once standing
    s = np.full(len(T), 0.156)
    s[T == 9.0], s[T == 9.5] = 0.1610, 0.1612
    s[T >= 10.0] = 0.146
    return s


def _embeddings():
    """[N, 2 views, 2 dims]: 'full' is static; the chair tile rotates only while she rises."""
    step = np.zeros(len(T))
    step[T == 9.0], step[T == 9.5], step[T == 10.0], step[T == 10.5] = 0.04, 0.20, 0.18, 0.16
    ang = np.cumsum(step)
    tile = np.stack([np.cos(ang), np.sin(ang)], 1)
    full = np.tile([1.0, 0.0], (len(T), 1))
    return np.stack([full, tile], 1).astype(np.float32)


def _searcher(action_weight):
    n = len(T)
    index = SimpleNamespace(emb=_embeddings(), view_names=["full", "s2_00"], fps=FPS,
                            times=T, video_ids=np.array(["V4"] * n), segments={"V4": (0, n)})
    s = Searcher.__new__(Searcher)  # skip the encoder: similarities are fixed below
    s.index, s.temporal, s.resid, s.agg = index, True, 0.0, "mean_full_max"
    s.window = 3  # 1 s at 2 fps, as in cp1
    s.action_weight, s.action_lag = action_weight * 0, 1
    sims = np.stack([np.full(n, 0.12), _raw_tile_scores()], 1)
    s.view_sims = lambda text: sims
    return s


def _top_time(s, text):
    rank, _ = s.ranked(text)
    return float(T[int(np.argmax(rank))])


def test_baseline_reproduces_the_q13_miss():
    # cp1 ranking (action term off): smoothing favours the seated plateau -> 9.0 s, outside the window
    t = _top_time(_searcher(0.0), ACTION)
    assert t == 9.0 and not RISE[T == t][0]


def test_action_term_finds_the_rising_frame():
    t = _top_time(_searcher(1.0), ACTION)
    assert RISE[T == t][0], f"expected 9.5-10.5 s, got {t}"


def test_static_query_is_unchanged():
    before, _ = _searcher(0.0).ranked(STATIC)
    after, _ = _searcher(1.0).ranked(STATIC)
    np.testing.assert_array_equal(before, after)


def test_action_gate():
    assert is_action_query(ACTION)
    assert is_action_query("someone in light blue reaching toward the drinks")
    assert is_action_query("a person bending over a bag on the floor")
    assert not is_action_query(STATIC)
    assert not is_action_query("An orange boom lift parked near cars.")  # noun, not the verb
    assert not is_action_query("a pedestrian walking left across the foreground")  # locomotion excluded


def test_no_motion_no_bonus():
    emb = np.tile(_embeddings()[:1], (len(T), 1, 1))  # nothing changes
    m = view_motion(emb, np.ones(len(T), int), {"V4": (0, len(T))}, 1)
    assert np.allclose(m, 0)
    assert np.allclose(action_bonus(_raw_tile_scores(), m, {"V4": (0, len(T))}, 1.0), 0)
