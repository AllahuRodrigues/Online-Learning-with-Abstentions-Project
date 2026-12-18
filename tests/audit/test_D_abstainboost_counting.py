"""AbstainBoost claims in the report (Sec. 6 'AbstainBoost') and the planned negative result.

1. P(a fixed n-subset of t0 rounds is all clean | ceil(t0/2) uniformly random corrupted) <= 2^-n.
2. Hence any family W of n-subsets with |W| < 2^n is made all-dirty by SOME fixed pattern.
   We compute the EXACT minimum family size (MILP) for small t0, n, to see how loose 2^n is.
3. Yu-Blanchard v2 Theorem 2 parameters (proof in App. B.2):
       eps = d^2 log^{5/3}(T) T^-alpha, m = ceil(8 log(dT/eps)), N = ceil(2000 d^2 / eps),
       L = sum_{k <= mN} 2^k C(T, k).
   Natural log assumed (the paper writes 'log'). Writes results/audit/abstainboost_params.csv.
"""
import csv
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import gammaln

OUT = Path(__file__).resolve().parents[2] / "results" / "audit"


@pytest.mark.parametrize("t0", [10, 20, 41, 60])
def test_fixed_subset_clean_prob_at_most_2_pow_minus_n(t0):
    c = math.ceil(t0 / 2)
    for n in range(1, 11):
        p = math.comb(t0 - c, n) / math.comb(t0, n)
        assert p <= 2.0 ** -n + 1e-15


def min_family(t0, n):
    """Smallest family of n-subsets of [t0] such that every clean set (size t0 - ceil(t0/2))
    contains a member. Exact via 0/1 integer program."""
    c = math.ceil(t0 / 2)
    subsets = list(combinations(range(t0), n))
    cleans = list(combinations(range(t0), t0 - c))
    A = np.array([[set(s) <= set(C) for s in subsets] for C in cleans], dtype=float)
    res = milp(c=np.ones(len(subsets)), constraints=LinearConstraint(A, lb=1, ub=np.inf),
               integrality=np.ones(len(subsets)), bounds=Bounds(0, 1))
    assert res.success
    return int(round(res.fun))


@pytest.mark.parametrize("t0,n", [(6, 1), (6, 2), (8, 1), (8, 2), (8, 3), (10, 2), (10, 3)])
def test_two_pow_n_is_a_valid_but_loose_lower_bound(t0, n):
    c = math.ceil(t0 / 2)
    exact = min_family(t0, n)
    averaging = math.comb(t0, n) / math.comb(t0 - c, n)
    assert exact >= 2 ** n and exact >= math.ceil(averaging - 1e-9)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "abstainboost_cover.csv"
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["t0", "n", "exact_min_family", "2^n", "averaging_bound"])
        w.writerow([t0, n, exact, 2 ** n, round(averaging, 2)])


def log10_L(T, mN):
    k = np.arange(0, int(min(mN, T)) + 1, dtype=float)
    logs = k * math.log(2) + gammaln(T + 1) - gammaln(k + 1) - gammaln(T - k + 1)
    mx = logs.max()
    return (mx + math.log(np.exp(logs - mx).sum())) / math.log(10)


def test_parameter_table():
    rows = []
    for d in (1, 2):
        for alpha in (0.25, 1 / 3):
            for e in (4, 6, 8, 9, 10, 11, 12, 14, 16):
                T = 10.0 ** e
                eps = d * d * math.log(T) ** (5 / 3) * T ** -alpha
                if eps >= 1:
                    rows.append([d, round(alpha, 3), f"1e{e}", round(eps, 3), "", "", "", "vacuous (eps>=1)"])
                    continue
                m = math.ceil(8 * math.log(d * T / eps))
                N = math.ceil(2000 * d * d / eps)
                mN = m * N
                l10 = log10_L(T, mN) if mN < 5e7 else mN * math.log10(2 * T)  # upper estimate
                note = "18*eps*T >= T: abstention bound vacuous" if 18 * eps >= 1 else "non-vacuous abstention"
                if alpha > 0.33:
                    note += "; MisErr <~ T^{3a} = T: vacuous"
                rows.append([d, round(alpha, 3), f"1e{e}", round(eps, 4), m, N, f"{l10:.3g}", note])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "abstainboost_params.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "alpha", "T", "eps", "m", "N", "log10_L", "note"])
        w.writerows(rows)
    first = [r for r in rows if r[0] == 1 and r[1] == 0.25 and r[3] != "" and isinstance(r[4], int)][0]
    assert first[2] in ("1e9", "1e10")  # eps < 1 first happens near T = 1e9-1e10 for d=1, alpha=1/4
