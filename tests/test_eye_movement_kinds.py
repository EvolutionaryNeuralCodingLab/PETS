"""Kinds of eye movements, on a made-up lizard whose head and eyes are known exactly."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.analysis import eye_movement_kinds as kinds
from eye_tracking_system_tools.analysis.eye_movements import Settings
from eye_tracking_system_tools.analysis.head_turn import Head, Link

S = Settings()
MAP = np.array([[0.9, 0.1], [-0.2, 0.8], [0.3, -0.3]])  # head axes -> eye that makes up for it
N, MS = 6000, 16.0
WAY = MAP[0] / np.hypot(*MAP[0])  # what makes up for a turn about the first axis


def lizard(events=(), noise=0.02):
    """Two eyes that make up slowly for a gently turning head.

    ``events``: (frame, head turn about axis 0 per frame, eye steps along WAY per frame, eyes).
    """
    t = np.arange(N) * MS
    rng = np.random.default_rng(0)
    head = np.stack([2 * np.sin(t / f) for f in (700.0, 900.0, 1100.0)], 1)
    eyes = {e: head @ MAP + rng.normal(0, noise, (N, 2)) for e in "LR"}
    for at, turns, steps, which in events:
        n = max(len(turns), len(steps))
        turn = np.r_[turns, np.zeros(n - len(turns))]
        head[at : at + n, 0] += np.cumsum(turn)
        head[at + n :, 0] += np.sum(turn)
        for e in which:
            step = np.r_[steps, np.zeros(n - len(steps))]
            eyes[e][at : at + n] += np.outer(np.cumsum(step), WAY)
            eyes[e][at + n :] += np.sum(step) * WAY
    out = []
    for e in "LR":
        x = np.sin(np.radians(eyes[e])) * 100
        out.append(
            pd.DataFrame(
                dict(ms_axis=t, eye_frame=np.arange(N) * 1.0, k_phi=eyes[e][:, 0],
                     k_theta=eyes[e][:, 1], center_x=x[:, 0], center_y=x[:, 1])
            )
        )
    return *out, Head(t, head)


def at(m, frame, eye="L"):
    q = m[(m.eye == eye) & (m.start_row - 1 <= frame) & (m.end_row >= frame)]
    assert len(q) == 1, m[m.eye == eye][["start_row", "end_row", "kind"]]
    return q.iloc[0]


# the head turns; the eye jumps with it, then goes back against it, slower
GAZE = (3000, [2, 2, 2, 2, 2, 2], [-5, -5, 2, 2, 2], "LR")


def test_the_link_is_learned_from_slow_movement():
    left, right, head = lizard([GAZE])
    m, _ = kinds.find_and_name(left, right, head)
    link = Link(left, m[m.eye == "L"], head)
    assert link.n > 200 and link.explained() > 0.9
    assert np.allclose(link.maps[0], MAP, atol=0.05)


def test_a_jump_with_the_head_and_its_return():
    left, right, head = lizard([GAZE])
    m, _ = kinds.find_and_name(left, right, head)
    jump, back = at(m, 3000), at(m, 3003)
    assert (jump.kind, jump["head"]) == ("saccade", "with")
    assert (back.kind, back["head"]) == ("compensation", "against")
    assert back.compensation_share == pytest.approx(1, abs=0.15)


def test_the_same_without_head_data():
    left, right, _ = lizard([GAZE])
    m, _ = kinds.find_and_name(left, right, None)
    assert (at(m, 3000).kind, at(m, 3000)["head"]) == ("saccade", "unknown")
    assert at(m, 3003).kind == "return, head unknown"


def still(head):
    """The same head, not turning around the event."""
    h = head.turned.copy()
    h[2980:3040] = h[2980]
    return Head(head.ms, h)


def test_a_return_while_the_head_is_still_is_unclear():
    left, right, head = lizard([(3000, [], [-5, -5, 2, 2, 2], "LR")])
    m, _ = kinds.find_and_name(left, right, still(head))
    assert (at(m, 3000).kind, at(m, 3000)["head"]) == ("saccade", "still")
    assert at(m, 3003).kind == "unclear"


def test_a_large_jump_against_a_small_turn_is_a_saccade():
    left, right, head = lizard([(3000, [0.5, 0.5], [6, 6], "LR")])
    m, _ = kinds.find_and_name(left, right, head)
    q = at(m, 3000)
    assert (q.kind, q["head"]) == ("saccade", "against") and q.compensation_share < 0.25
    # the limit can change without finding anything again
    again = kinds.decide(m, dataclasses.replace(S, compensation_least_share=0.0))
    assert at(again, 3000).kind == "compensation"


def test_slow_movement_against_the_head_is_compensation_and_without_it_a_drift():
    left, right, head = lizard([(3000, [0.5] * 6, [0.5] * 6, "LR")])
    assert at(kinds.find_and_name(left, right, head)[0], 3003).kind == "compensation"
    q = at(kinds.find_and_name(left, right, still(head))[0], 3003)
    assert (q.kind, q["head"]) == ("slow drift", "still")


def test_the_other_eye():
    left, right, head = lizard([(3000, [], [6, 6], "LR"), (3500, [], [6, 6], "L"), (4000, [], [6, 6], "L")])
    right.loc[4001, ["k_phi", "k_theta", "center_x", "center_y"]] = np.nan
    m, _ = kinds.find_and_name(left, right, head)
    both = at(m, 3000)
    assert both.other_eye == "moved"
    assert both.other_movement == at(m, 3000, "R").movement
    assert at(m, 3500).other_eye in ("still", "moved")
    assert at(m, 3500).other_eye == "still"
    assert at(m, 4000).other_eye == "not tracked"


def test_a_saccade_in_one_eye_only_is_flagged_and_still_counted():
    slow = [0.4] * 8
    left, right, head = lizard([(3000, [], [6, 6], "LR"), (3500, [], [6, 6], "L"), (4000, [], [6, 6], "L"), (4500, [], slow, "L")])
    right.loc[4001, ["k_phi", "k_theta", "center_x", "center_y"]] = np.nan
    m, _ = kinds.find_and_name(left, right, head)
    assert at(m, 3500).one_eye_only and at(m, 3500).kind == "saccade" and at(m, 3500).counted
    assert not at(m, 3000).one_eye_only and not at(m, 3000, "R").one_eye_only
    assert not at(m, 4000).one_eye_only  # nobody knows what the other eye did
    assert m[m.one_eye_only].kind.eq("saccade").all()  # never a slow movement


def test_a_hole_in_the_head_data_is_not_a_still_head():
    left, right, head = lizard([GAZE])
    keep = np.r_[0:2990, 3020:N]
    m, _ = kinds.find_and_name(left, right, Head(head.ms[keep], head.turned[keep]))
    assert at(m, 3000)["head"] == "unknown"
    assert at(m, 3003).kind == "return, head unknown"


def test_a_block_with_no_movements():
    left, right, head = lizard()
    m, samples = kinds.find_and_name(left, right, head)
    assert len(m) == len(samples) == 0 and "kind" in m


def test_every_movement_gets_one_kind():
    m, _ = kinds.find_and_name(*lizard([GAZE]))
    assert set(m.kind) <= set(kinds.KINDS) and (m.why != "").all()
