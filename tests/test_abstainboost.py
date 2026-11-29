"""AbstainBoost pieces: the sample estimates, and Boosting's guarantee from Theorem 8."""
from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from abstention.abstainboost import NONE, AbstainBoost, Boosting, oracle_family
from abstention.adversaries import Boundary
from abstention.classes import Intervals, Thresholds
from abstention.simulate import run


@pytest.mark.parametrize("cls,target", [(Thresholds, Thresholds(0.5)), (Intervals, Intervals(0.4, 0.6))])
@pytest.mark.parametrize("k", [1, 2])
def test_rho_hat_is_the_u_statistic(cls, target, k):
    """rho_hat = fraction of k-subsets of the sample shattered by the version space."""
    rng = np.random.default_rng(0)
    for _ in range(100):
        xs = rng.random(rng.integers(0, 5))
        ys = np.array([target.label(x) for x in xs], dtype=int)
        sample = rng.random(rng.integers(k, 8))
        shattered = sum(all(cls.realizable(np.append(xs, S), np.append(ys, b))
                            for b in product((0, 1), repeat=k))
                        for S in combinations(sample, k))
        assert cls.rho_hat(xs, ys, sample, k) == pytest.approx(shattered / comb(len(sample), k))


def test_boosting_abstains_rarely_when_a_good_expert_speaks():
    """Theorem 8: rounds where Boosting abstains but an expert with < M mistakes
    predicted number at most s_max * (#layers), whatever the other experts do."""
    rng = np.random.default_rng(1)
    L, T, s_max, M = 37, 3000, 4, 5
    boost = Boosting(L, s_max, M)
    missed = 0
    for _ in range(T):
        y = int(rng.integers(2))
        rec = rng.choice([NONE, 0, 1], size=L)  # adversarial-looking noise
        rec[0] = y if rng.random() < 0.3 else NONE  # expert 0: never wrong, speaks sometimes
        y_hat = boost.predict(rec)
        missed += y_hat is None and rec[0] != NONE
        boost.update(rec, y)
    assert missed <= s_max * boost.n_layers


def test_abstainboost_runs_end_to_end():
    target = Intervals(0.5, 0.52)
    learner = AbstainBoost(Intervals, 300, oracle_family(size=40, decoys=5))
    out = run(target, learner, Boundary(0.5, [0.5, 0.52], 0.01), 300, seed=0)
    assert out["mistakes"][-1] < 300
