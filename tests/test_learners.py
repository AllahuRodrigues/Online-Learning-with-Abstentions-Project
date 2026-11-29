"""Guarantees from the papers that hold on every run, not just in expectation."""
import math

import pytest

from abstention.adversaries import Bisection, Boundary, NoInjection, Shadow, Uncertain
from abstention.classes import Intervals, Thresholds
from abstention.learners import (Disagreement, GoelVC1, ReplaySafe, WeightedHistory,
                                 WeightedKnownMu)
from abstention.simulate import run

T = 400


def adversaries(target, cls):
    advs = [NoInjection(), Boundary(0.5, [target.theta] if cls is Thresholds
                                    else [target.a, target.b], 0.05)]
    return advs + ([Bisection(0.5)] if cls is Thresholds else [])


TARGETS = [(Thresholds, Thresholds(0.5)), (Intervals, Intervals(0.45, 0.47))]


@pytest.mark.parametrize("cls,target", TARGETS)
def test_disagreement_never_errs(cls, target):
    for adv in adversaries(target, cls):
        out = run(target, Disagreement(cls, T), adv, T, seed=0)
        assert out["mistakes"][-1] == 0


@pytest.mark.parametrize("cls,target", TARGETS)
@pytest.mark.parametrize("beta", [0.05, 0.25])
def test_weighted_history_mistake_bound(cls, target, beta):
    """BEGNY26 Thm 4.1 (2): MisErr <= 2 beta T / (log(4/3) + 2 beta), on every run."""
    bound = 2 * beta * T / (math.log(4 / 3) + 2 * beta)
    for adv in adversaries(target, cls):
        out = run(target, WeightedHistory(cls, T, beta), adv, T, seed=1)
        assert out["mistakes"][-1] <= bound


@pytest.mark.parametrize("cls,target", TARGETS)
@pytest.mark.parametrize("beta", [4.0, float(T)])
def test_weighted_known_mu_mistake_bound(cls, target, beta):
    """BEGNY26 Thm 3.1: MisErr <= d log(1 + beta) / log(4/3), on every run."""
    bound = cls.vc_dim * math.log(1 + beta) / math.log(4 / 3)
    for adv in adversaries(target, cls):
        out = run(target, WeightedKnownMu(cls, T, beta), adv, T, seed=2)
        assert out["mistakes"][-1] <= bound


@pytest.mark.parametrize("a", [5, 20])
def test_goel_vc1_mistake_bound(a):
    """GHMS23 Lemma 6.2: MisErr <= 2T/a (the proof's argument is deterministic)."""
    target = Thresholds(0.5)
    for adv in adversaries(target, Thresholds):
        out = run(target, GoelVC1(Thresholds, T, a), adv, T, seed=3)
        assert out["mistakes"][-1] <= 2 * T / a


EMPTY = Intervals(1.0, 0.0)  # labels every point 0


@pytest.mark.parametrize("beta", [0.01, 0.1, 0.25])
def test_theorem1_shadow_forces_abstention_on_every_clean_round(beta):
    """Our Theorem 1: under Shadow, Algorithm 2 abstains on all clean rounds."""
    out = run(EMPTY, WeightedHistory(Intervals, 200, beta), Shadow(), 200, seed=5)
    assert out["clean_abstentions"][-1] == out["n_clean"] == 100


@pytest.mark.parametrize("cls,target", [(Intervals, EMPTY), (Intervals, Intervals(0.4, 0.45)),
                                        (Thresholds, Thresholds(0.3))])
def test_replay_safe_sees_exactly_the_clean_stream(cls, target):
    """Our Theorem 3 mechanism: under a replay adversary, ReplaySafe's clean-round
    behavior is identical to Algorithm 2 on the clean stream with no injections at all.
    Same seed => same clean draws, since neither adversary touches the random stream."""
    n, beta = 150, 0.1
    attacked = run(target, ReplaySafe(cls, 2 * n, beta), Shadow(), 2 * n, seed=6)
    clean_only = run(target, WeightedHistory(cls, n, beta), NoInjection(), n, seed=6)
    assert attacked["n_clean"] == n
    assert attacked["clean_abstentions"][-1] == clean_only["clean_abstentions"][-1]
    assert attacked["mistakes"][-1] == clean_only["mistakes"][-1]


@pytest.mark.parametrize("beta", [0.05, 0.25])
def test_replay_safe_keeps_the_mistake_bound(beta):
    """Our Proposition 2: the deterministic bound holds against any adversary."""
    target = Intervals(0.45, 0.47)
    bound = 2 * beta * T / (math.log(4 / 3) + 2 * beta)
    for adv in [NoInjection(), Shadow(), Uncertain(Intervals, 0.5),
                Boundary(0.5, [target.a, target.b], 0.01)]:
        out = run(target, ReplaySafe(Intervals, T, beta), adv, T, seed=7)
        assert out["mistakes"][-1] <= bound
