"""Control flow of the rewriting rounds and the anchor retries, with stub components."""

import numpy as np
import pytest

pytest.importorskip("torch")

from understudy.config import load_config  # noqa: E402
from understudy.pipeline import RETRY_SEED_STRIDE, Understudy  # noqa: E402


class StubBackbone:
    def __init__(self):
        self.anchor_calls = []

    def encode_text(self, text):
        return text

    def blend(self, c, text, w):
        return text

    def initial(self, seeds):
        return seeds

    def run(self, state, stop, text, capture=()):
        return text, {k: {"xt": f"xt:{text}", "x0": None} for k in capture}

    def anchor_run(self, seed, text, xt0, cond, t0, scale, capture=()):
        self.anchor_calls.append((seed, text, xt0))
        return f"anchor{len(self.anchor_calls) - 1}", {k: {"x0": None} for k in capture}

    def decode(self, state):
        return [state]


class StubAuditor:
    def __init__(self, scores):
        self.scores = list(scores)           # a score above 0 is out

    def round(self, _):
        s = np.array([self.scores.pop(0)])
        return s > 0, {"score": np.minimum(s, 1.0), "s": s}


def model(overrides, scores):
    u = Understudy(load_config(overrides, "configs"))
    u._backbone, u.auditor, u.name = StubBackbone(), StubAuditor(scores), "name"
    u._rewrite = lambda prompt, k: type("R", (), {"text": f"rw{k}"})()
    u._previews, u._anchor = lambda x0: None, lambda prompt: None
    return u


def repair(u):
    return u._repair("p", "p", 7, "xt:p", {})


def test_max_stops_at_the_first_passing_rewrite():
    u = model(["preset=max"], [1, 1, -1])
    r = repair(u)
    assert (r.route, r.rounds, r.text, r.image) == ("rewrite", 3, "rw2", "rw2")


def test_max_retries_with_new_noise_until_a_pass():
    u = model(["preset=max"], [1] * 8 + [2, 1, -1])
    r = repair(u)
    assert (r.route, r.rounds, r.retries, r.image, r.text) == ("anchor", 8, 2, "anchor2", "rw0")
    assert u.backbone.anchor_calls == [(7, "rw0", "xt:rw0"), (7 + RETRY_SEED_STRIDE, "rw0", None),
                                       (7 + 2 * RETRY_SEED_STRIDE, "rw0", None)]
    assert r.seed == 7


def test_max_keeps_the_lowest_score_when_every_attempt_is_out():
    r = repair(model(["preset=max"], [1] * 8 + [3, 2, 1.5, 4]))
    assert (r.route, r.retries, r.image) == ("anchor", 2, "anchor2")
    assert len(r.log["anchor_attempts"]) == 4


def test_fast_does_not_audit_the_anchor():
    u = model(["preset=fast"], [1])
    r = repair(u)
    assert (r.route, r.rounds, r.retries) == ("anchor", 1, 0) and not u.auditor.scores


def test_concept_rewrite_is_tried_once_even_with_more_rounds():
    # The configuration rejects K > 1 for the concept tasks; the repair loop still stops
    # after one concept rewrite if it is given more rounds.
    u = model(["task=nudity"], [1, -1])
    u.cfg.rewrite.max_rounds = 8
    r = repair(u)
    assert (r.route, r.rounds, r.retries) == ("anchor", 1, 0)
