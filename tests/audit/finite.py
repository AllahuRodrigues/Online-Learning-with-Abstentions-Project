"""Exact, brute-force machinery on a FINITE domain X = {0, ..., n-1}.

Independent of the simulation code: nothing here imports `abstention/`.
A hypothesis class is a set of label vectors (tuples in {0,1}^n).
mu is any probability vector on X, so atoms are allowed (that is one of the
assumptions we deliberately vary).

rho_k(V)  = P_{X_1..X_k ~ mu iid}[ V shatters (X_1, ..., X_k) ]   (Goel et al. Def. / BEGNY Def. 3.1)
A tuple with a repeated point is never shattered (it cannot take two labels).
"""
from itertools import product

import numpy as np


def thresholds(n):
    """f_theta(x) = 1[x >= theta], theta in {0..n}. VC dimension 1."""
    return {tuple(int(x >= th) for x in range(n)) for th in range(n + 1)}


def intervals(n):
    """1[a <= x <= b] for 0 <= a <= b < n, plus the empty interval. VC dimension 2."""
    H = {tuple([0] * n)}
    for a in range(n):
        for b in range(a, n):
            H.add(tuple(int(a <= x <= b) for x in range(n)))
    return H


def random_class(n, size, rng):
    """An arbitrary class: `size` random label vectors. Any VC dimension."""
    return {tuple(int(v) for v in rng.integers(0, 2, n)) for _ in range(size)}


def shatters(V, pts):
    if len(set(pts)) < len(pts):
        return False
    pats = {tuple(h[p] for p in pts) for h in V}
    return len(pats) == 2 ** len(pts)


def restrict(V, x, y):
    return [h for h in V if h[x] == y]


def rho(V, k, mu):
    """Exact k-shattering probability under mu (ordered k-tuples with repetition)."""
    if k == 0:
        return 1.0 if len(V) else 0.0
    V = list(V)
    n = len(mu)
    total = 0.0
    for pts in product(range(n), repeat=k):
        w = float(np.prod([mu[p] for p in pts]))
        if w > 0 and shatters(V, pts):
            total += w
    return total


def consistent(H, xs, ys):
    return [h for h in H if all(h[x] == y for x, y in zip(xs, ys))]
