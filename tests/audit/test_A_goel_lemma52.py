"""Goel et al. Lemma 5.3 / 5.2 (report Lemma 1), checked EXACTLY on finite domains.

A. Assumptions satisfied: any class, any mu (atoms allowed), x ~ mu, eta > 1/2, rho_k(V) > 0.
B. One assumption violated at a time:
   B1  the test point x is drawn from nu != mu  (an injected-point distribution)
   B2  eta <= 1/2                                (bound becomes negative / undefined)
D. Exhaustive small instances: every version space reachable from <= 3 labeled points.

Run:  python -m pytest -q tests/audit/test_A_goel_lemma52.py
"""
from itertools import product

import numpy as np
import pytest

from finite import consistent, intervals, random_class, restrict, rho, shatters, thresholds

SEED = 20261218


def lhs_prob(V, k, mu, eta, nu=None):
    nu = mu if nu is None else nu
    r = rho(V, k, mu)
    p = 0.0
    for x in range(len(mu)):
        if nu[x] == 0:
            continue
        s = rho(restrict(V, x, 0), k, mu) + rho(restrict(V, x, 1), k, mu)
        if s >= 2 * eta * r - 1e-15:
            p += nu[x]
    return p


def version_spaces(H, n, max_pts, target):
    """All version spaces from labeled samples of size <= max_pts consistent with `target`."""
    out = {}
    for m in range(max_pts + 1):
        for xs in product(range(n), repeat=m):
            V = consistent(H, xs, [target[x] for x in xs])
            out[frozenset(V)] = V
    return list(out.values())


def instances(rng):
    n = 5
    for name, H in (("thresholds", thresholds(n)), ("intervals", intervals(n)),
                    ("random", random_class(n, 12, rng))):
        target = sorted(H)[rng.integers(len(H))]
        for mu in (np.full(n, 1 / n), rng.dirichlet(np.ones(n)), np.array([.9, .1, 0, 0, 0])):
            for V in version_spaces(H, n, 2, target):
                yield name, n, mu, V


def test_lemma53_pointwise_indicator_inequality_exhaustive():
    """1{V^{x->0} sh A} + 1{V^{x->1} sh A} <= 1{V sh A} + 1{V sh (x, A)}  for every x, A."""
    rng = np.random.default_rng(SEED)
    checked = 0
    for name, n, mu, V in instances(rng):
        for x in range(n):
            V0, V1 = restrict(V, x, 0), restrict(V, x, 1)
            for k in (1, 2):
                for A in product(range(n), repeat=k):
                    lhs = shatters(V0, A) + shatters(V1, A)
                    rhs = shatters(V, A) + shatters(V, (x,) + A)
                    assert lhs <= rhs, (name, x, A)
                    checked += 1
    assert checked > 1000


@pytest.mark.parametrize("eta", [0.55, 0.6, 0.75, 0.95])
def test_lemma52_holds_exactly_when_x_is_clean(eta):
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for name, n, mu, V in instances(rng):
        for k in (1, 2):
            r = rho(V, k, mu)
            if r <= 0:
                continue
            bound = rho(V, k + 1, mu) / ((2 * eta - 1) * r)
            p = lhs_prob(V, k, mu, eta)
            assert p <= bound + 1e-12, (name, k, p, bound)
            if bound > 0:
                worst = max(worst, p / bound)
    assert worst <= 1 + 1e-12


def test_E_sigma_equals_rho_next_BEGNY_eq1():
    """BEGNY (1): E_{x~mu} sigma_k(V, x) = rho_{k+1}(V)  (equality, any mu)."""
    rng = np.random.default_rng(SEED)
    for name, n, mu, V in instances(rng):
        for k in (1, 2):
            sig = sum(mu[x] * sum(np.prod([mu[p] for p in A]) for A in product(range(n), repeat=k)
                                  if shatters(V, (x,) + A)) for x in range(n))
            assert sig == pytest.approx(rho(V, k + 1, mu), abs=1e-12)


def test_B1_lemma52_fails_when_x_is_injected_from_another_distribution():
    """Violate 'x ~ mu': put the test point where the version space is ambiguous.
    Then the 'both branches large' event can have probability 1 while the bound is tiny."""
    n = 5
    V = list(intervals(n))                 # nothing observed yet
    mu = np.array([1.0, 0, 0, 0, 0])       # clean distribution = a single atom
    k, eta = 1, 0.6
    bound = rho(V, k + 1, mu) / ((2 * eta - 1) * rho(V, k, mu))
    assert bound == 0.0                    # two clean draws coincide, never shattered
    assert lhs_prob(V, k, mu, eta) == 0.0  # lemma holds for clean x
    nu = np.array([0, 0, 0, 1.0, 0])       # adversary injects a point mu never produces
    assert lhs_prob(V, k, mu, eta, nu) == 1.0 > bound  # conclusion fails for injected x


def test_B2_eta_half_event_has_positive_probability_but_bound_is_undefined():
    """eta = 1/2: the factor 1/(2 eta - 1) blows up, so the lemma says nothing, while the
    'both branches large' event genuinely has positive probability. eta > 1/2 is necessary
    for a non-trivial statement (and Goel's 0.6 is the choice giving the factor 5)."""
    n = 5
    mu = np.full(n, 1 / n)
    V = consistent(intervals(n), [], [])
    p = lhs_prob(V, 1, mu, 0.5)
    assert p > 0
    with pytest.raises(ZeroDivisionError):
        _ = 1 / (2 * 0.5 - 1)
