"""The fast closed forms in classes.py are checked against slow brute force."""
from itertools import combinations, product

import numpy as np
import pytest

from abstention.classes import Intervals, Thresholds

CLASSES = [(Thresholds, Thresholds(0.5)), (Intervals, Intervals(0.4, 0.6))]


def brute_shattered(cls, xs, ys):
    """All index sets U (size >= 1) whose every relabeling stays realizable."""
    found = set()
    for size in range(1, cls.vc_dim + 2):
        for U in combinations(range(len(xs)), size):
            ok = True
            for bits in product((0, 1), repeat=size):
                y2 = ys.copy()
                y2[list(U)] = bits
                ok = ok and cls.realizable(xs, y2)
            if ok:
                found.add(U)
    return found


def fast_shattered(cls, xs, ys):
    singles, pairs = cls.shattered_sets(xs, ys)
    return {(int(i),) for i in singles} | {tuple(sorted(map(int, p))) for p in pairs}


@pytest.mark.parametrize("cls,target", CLASSES)
def test_shattered_sets_match_brute_force(cls, target):
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = rng.integers(0, 8)
        # Coarse grid so duplicates happen; they must never be shattered.
        xs = rng.integers(0, 10, n) / 10
        ys = np.array([target.label(x) for x in xs], dtype=int)
        assert fast_shattered(cls, xs, ys) == brute_shattered(cls, xs, ys)


@pytest.mark.parametrize("cls,target", CLASSES)
@pytest.mark.parametrize("k", [1, 2])
def test_rho_matches_monte_carlo(cls, target, k):
    """rho_k = P(k fresh uniform points are shattered by the version space)."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        xs = rng.random(rng.integers(0, 6))
        ys = np.array([target.label(x) for x in xs], dtype=int)
        hits, draws = 0, 4000
        for _ in range(draws):
            z = rng.random(k)
            hits += all(cls.realizable(np.append(xs, z), np.append(ys, bits))
                        for bits in product((0, 1), repeat=k))
        assert abs(hits / draws - cls.rho(xs, ys, k)) < 0.03
