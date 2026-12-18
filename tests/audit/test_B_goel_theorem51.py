"""Goel et al. Theorem 5.1 (report Theorem 2) and Algorithm 1, tested against its literal constants.

Theorem 5.1 (arXiv v2) states E[Mis] <= d^2 log T and E[Abs] <= 6d for Algorithm 1 with
alpha_k = T^{-k}. Its proof treats level 1 as the disagreement phase, but the printed
pseudocode runs the rho_k rule at levels d..1 and only then the disagreement phase.

  reading A (pseudocode as printed): level 1 uses the rho_1 rule  -> mistakes there are uncounted
  reading B (proof's reading):       level 1 = disagreement phase -> abstention bound at level 1 fails

For d = 1 we exhibit a violation of the literal constant under EACH reading.
We also check the corrected statements:
  Mis <= d + d(d+1)/2 * ln T / ln(5/3)        (every run, reading A)
  E[Abs] <= 5 + d (printed 'if')  and  <= 5 (while-loop)   (our re-summation; Monte Carlo sanity only)
and that the printed single 'if' level drop can abstain on a point whose label is already known.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from finite import consistent, intervals, restrict, rho

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from abstention.adversaries import Boundary, NoInjection, Uncertain  # noqa: E402
from abstention.classes import Intervals, Thresholds  # noqa: E402
from abstention.learners import GoelKnownMu, WeightedKnownMu  # noqa: E402
from abstention.simulate import run  # noqa: E402

SEED = 20261218


# ---------- reading A: printed pseudocode, thresholds on [0,1], mu = Uniform ----------
def goel_alg1_thresholds_reading_A(T, theta, adversary):
    """Exact Algorithm 1 for thresholds (d = 1). Version space: theta in (lo, hi]."""
    lo, hi, k, mistakes = 0.0, 1.0, 1, 0
    for t in range(T):
        x = adversary(lo, hi, theta)
        y = int(x >= theta)
        if k == 1:
            g = hi - lo
            w0 = (hi - x) if lo < x < hi else (g if x <= lo else 0.0)  # rho_1(V^{x->0})
            w1 = (x - lo) if lo < x < hi else (g if x >= hi else 0.0)  # rho_1(V^{x->1})
            if min(w0, w1) >= 0.6 * g:
                pred = None
            else:
                pred = int(w1 > w0)
        else:  # disagreement phase
            pred = None if lo < x < hi else int(x >= hi)
        mistakes += pred is not None and pred != y
        if y == 0:
            lo = max(lo, x)
        else:
            hi = min(hi, x)
        if k == 1 and hi - lo <= 1.0 / T:
            k = 0
    return mistakes


def bisecting_adversary(lo, hi, theta):
    """Adaptive injection just past the midpoint, on the side that makes the rho_1 rule wrong."""
    mid, eps = (lo + hi) / 2, (hi - lo) * 1e-6
    if theta > mid:
        return min(mid + eps, (mid + theta) / 2)  # label 0, larger branch is '1'
    return max(mid - eps, theta)                   # label 1, larger branch is '0' (ties -> 0)


@pytest.mark.parametrize("T", [1000, 2 ** 14, 2 ** 20])
def test_reading_A_violates_literal_mistake_constant_d1(T):
    m = goel_alg1_thresholds_reading_A(T, 0.5, bisecting_adversary)
    corrected = 1 + 1 * 2 / 2 * math.log(T) / math.log(5 / 3)
    assert m <= corrected                 # our corrected bound holds
    assert m > 1 ** 2 * math.log(T)       # literal 'd^2 log T' (natural log) fails
    assert m >= math.floor(math.log2(T))  # ~ log2 T mistakes
    print(f"T={T}: mistakes={m}, d^2 ln T={math.log(T):.2f}, d^2 log2 T={math.log2(T):.2f}, "
          f"corrected={corrected:.2f}")


# ---------- reading B: level 1 is the disagreement phase from the start (d = 1) ----------
def test_reading_B_violates_literal_abstention_constant_d1():
    T, runs = 1000, 2000
    rng = np.random.default_rng(SEED)
    abst = np.empty(runs)
    for r in range(runs):
        xs = rng.random(T)
        lo, hi, a = 0.0, 1.0, 0
        for x in xs:  # no injections, theta* = 0.5: every abstention is charged
            if lo < x < hi:
                a += 1
            if x < 0.5:
                lo = max(lo, x)
            else:
                hi = min(hi, x)
        abst[r] = a
    mean, se = abst.mean(), abst.std(ddof=1) / math.sqrt(runs)
    print(f"reading B, d=1, T={T}: E[Abs] ~ {mean:.2f} +- {se:.2f} (6d = 6; 2 H_T = {2*sum(1/i for i in range(1, T+1)):.2f})")
    assert mean - 4 * se > 6


# ---------- corrected bounds on the repo implementation (while-loop variant) ----------
CASES = [(Thresholds, Thresholds(0.5)), (Intervals, Intervals(0.45, 0.55))]


@pytest.mark.parametrize("cls,target", CASES)
def test_while_variant_corrected_bounds(cls, target):
    T, runs, d = 400, 60, cls.vc_dim
    mis_bound = d + d * (d + 1) / 2 * math.log(T) / math.log(5 / 3)
    bounds = [target.theta] if cls is Thresholds else [target.a, target.b]
    report = []
    for adv in (NoInjection(), Boundary(0.5, bounds, 0.05), Uncertain(cls, 0.5)):
        abst = []
        for seed in range(runs):
            out = run(target, GoelKnownMu(cls, T), adv, T, seed)
            assert out["mistakes"][-1] <= mis_bound  # deterministic, every run
            abst.append(out["clean_abstentions"][-1])
        mean, se = np.mean(abst), np.std(abst, ddof=1) / math.sqrt(runs)
        report.append((adv.name, mean, se))
        assert mean <= 5 + 4 * se  # sanity check of E[Abs] <= 5 (NOT a proof)
    print(cls.__name__, report)


# ---------- printed single 'if' vs while: abstaining on a known label ----------
def goel_alg1_finite(H, mu, T, d, stream, f_star, use_while):
    V, k = list(H), d
    alpha = lambda j: T ** (-j)

    def drop():
        nonlocal k
        if use_while:
            while k >= 1 and rho(V, k, mu) <= alpha(k):
                k -= 1

    drop()
    abstained, mistakes = [], 0
    for x in stream:
        if k == 0:
            free = len({h[x] for h in V}) == 2
            pred = None if free else V[0][x]
        else:
            r0, r1, r = rho(restrict(V, x, 0), k, mu), rho(restrict(V, x, 1), k, mu), rho(V, k, mu)
            pred = None if min(r0, r1) >= 0.6 * r else int(r1 > r0)
        y = f_star[x]
        known = len({h[x] for h in V}) == 1
        abstained.append((pred is None, known))
        mistakes += pred is not None and pred != y
        V = restrict(V, x, y)
        if use_while:
            drop()
        elif k >= 1 and rho(V, k, mu) <= alpha(k):
            k -= 1  # printed: one level per round
    return abstained, mistakes


def test_printed_if_abstains_on_a_point_whose_label_is_known():
    n, T = 4, 100
    H = intervals(n)
    mu = np.array([1.0, 0, 0, 0])  # atom: every clean draw is point 0
    f_star = (1, 0, 0, 0)
    stream = [0] * 5               # all clean
    printed, _ = goel_alg1_finite(H, mu, T, 2, stream, f_star, use_while=False)
    fixed, _ = goel_alg1_finite(H, mu, T, 2, stream, f_star, use_while=True)
    assert sum(a for a, _ in printed) == 2          # = d charged abstentions
    assert printed[1] == (True, True)               # round 2: abstains although label is forced
    assert sum(a for a, _ in fixed) == 0


def test_begny_known_mu_bounds():
    T, runs = 300, 40
    for beta in (10.0, 60.0):
        abst = []
        for seed in range(runs):
            out = run(Intervals(0.45, 0.55), WeightedKnownMu(Intervals, T, beta),
                      Boundary(0.5, [0.45, 0.55], 0.05), T, seed)
            assert out["mistakes"][-1] <= 2 * math.log(1 + beta) / math.log(4 / 3)
            abst.append(out["clean_abstentions"][-1])
        assert np.mean(abst) <= 2 * T / beta
