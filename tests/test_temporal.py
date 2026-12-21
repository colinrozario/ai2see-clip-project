"""Unit tests for the before/after query parser and episode logic (no model or video needed).

    python -m pytest -q tests
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.temporal import TemporalQuery, allowed_mask, episode, parse  # noqa: E402


def test_parse_after_gone_multi_entity():
    q = parse("Show a pedestrian walking left across the foreground after the bus and bicycle are gone.")
    assert q.relation == "after" and q.anchor == "end"
    assert q.entities == ["the bus", "the bicycle"]
    assert q.main.startswith("Show a pedestrian walking left")


def test_parse_arrival_anchors_on_start():
    q = parse("A person on the left after the van arrives")
    assert (q.relation, q.anchor, q.entities) == ("after", "start", ["the van"])
    assert q.main == "A person on the left"  # 'left' as a place is not treated as leaving


def test_parse_before_leaving_anchors_on_end():
    q = parse("A dog before the red car drives away")
    assert (q.relation, q.anchor, q.entities) == ("before", "end", ["the red car"])


def test_no_relation_is_untouched():
    t = "Find someone riding a bicycle between parked cars."
    q = parse(t)
    assert q.relation is None and q.main == t


def test_episode_finds_run_around_peak():
    x = np.array([0, 0, 1, 5, 6, 4, 0, 0, 5, 0], float)
    assert episode(x, 3) == (3, 5)


def test_mask_after_end_and_absent_video_dropped():
    times = np.arange(20) * 0.5
    segments = {"A": (0, 10), "B": (10, 20)}
    sc = np.zeros(20)
    sc[3:5] = 1.0  # entity present only in video A at t=1.5..2.0
    tq = TemporalQuery(main="x", relation="after", entities=["e"], anchor="end")
    m = allowed_mask(tq, {"e": sc}, segments, times)
    assert not m[10:].any()            # video B has no reference event -> excluded
    assert m[:10].tolist() == [t > 2.5 for t in times[:10]]


def test_mask_returns_none_when_nothing_left():
    times = np.arange(10) * 0.5
    sc = np.zeros(10)
    sc[9] = 1.0  # reference at the very end -> no frame after it
    tq = TemporalQuery(main="x", relation="after", entities=["e"], anchor="end")
    assert allowed_mask(tq, {"e": sc}, {"A": (0, 10)}, times) is None
