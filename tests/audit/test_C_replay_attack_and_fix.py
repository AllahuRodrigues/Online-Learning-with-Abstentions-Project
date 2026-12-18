"""Report Lemma 3, Theorem 4 (replay attack), Prop. 5, Theorems 6-7 (ReplaySafe).

A. Assumptions satisfied: exact Sh(S) by brute force (BEGNY Sec. 4.1 definition, written here
   independently of the repo); Theorem 4 for many beta incl. beta > 1/4 and odd T.
B. One assumption violated at a time:
   B1 mu has atoms (clean draws repeat)          -> corollary count fails, Lemma 3 still holds
   B2 the copy is delayed by D rounds             -> attack weakens (recorded, not asserted)
   B3 only a fraction q of clean points copied    -> attack weakens (recorded)
C. Generalisation we can prove: under ANY replay adversary and ANY mu, ReplaySafe's clean-round
   decisions equal ReplaySafe's decisions on the clean stream with no injections (pathwise).
Writes results/audit/replay_variants.csv.
"""
import csv
import math
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from abstention.adversaries import Uncertain  # noqa: E402
from abstention.classes import Intervals, Thresholds  # noqa: E402
from abstention.learners import Disagreement, ReplaySafe, WeightedHistory  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "audit"
EMPTY = Intervals(1.0, 0.0)      # all labels 0
NARROW = Intervals(0.5, 0.505)


def run_custom(target, learner, T, adversary, clean_draw, rng, log=False):
    """Same protocol as the repo's simulate.run, but mu and the adversary are pluggable."""
    xs, ys, clean, rows = [], [], [], []
    mis = abst = 0
    for t in range(T):
        x = adversary(t, xs, ys, clean, rng)
        c = x is None
        if c:
            x = clean_draw(rng)
        pred = learner.predict(x)
        y = target.label(x)
        mis += pred is not None and pred != y
        abst += pred is None and c
        if log:
            rows.append((c, x, pred))
        learner.update(x, y, pred)
        xs.append(x), ys.append(y), clean.append(c)
    return mis, abst, sum(clean), rows


uniform = lambda rng: float(rng.random())


def grid(m):
    return lambda rng: float(rng.integers(m)) / m + 0.5 / m  # atoms at cell centres


def shadow(q=1.0, delay=1):
    """Copy the clean point from `delay` rounds ago with probability q (decided before the draw)."""
    def adv(t, xs, ys, clean, rng):
        j = t - delay
        if j >= 0 and clean[j] and rng.random() < q:
            return xs[j]
        return None
    return adv


none = lambda t, xs, ys, clean, rng: None


# ---------------- A: brute-force Sh(S) and Lemma 3 ----------------
def realizable_intervals(xs, ys):
    pos = [x for x, y in zip(xs, ys) if y == 1]
    if not pos:
        return True
    lo, hi = min(pos), max(pos)
    return not any(lo <= x <= hi and y == 0 for x, y in zip(xs, ys))


def brute_sh(xs, ys):
    n, out = len(xs), [()]
    for size in (1, 2, 3):
        for U in combinations(range(n), size):
            if all(realizable_intervals(xs, [b[U.index(i)] if i in U else ys[i] for i in range(n)])
                   for b in product((0, 1), repeat=size)):
                out.append(U)
    return out


def test_duplicate_positions_never_shattered_and_lemma3_premise():
    rng = np.random.default_rng(1)
    for _ in range(400):
        n = int(rng.integers(1, 8))
        xs = list(rng.integers(0, 5, n) / 5)
        ys = [NARROW.label(x) if rng.random() < .5 else EMPTY.label(x) for x in xs]
        if not realizable_intervals(xs, ys):
            continue
        sh = brute_sh(xs, ys)
        dup = {i for i in range(n) if xs.count(xs[i]) > 1}
        assert all(not (set(U) & dup) for U in sh)
        if all(xs.count(x) >= 2 for x in xs):
            assert sh == [()]


@pytest.mark.parametrize("beta", [1e-3, 0.1, 0.25, 1.0, 100.0])
@pytest.mark.parametrize("T", [201, 400])
def test_theorem4_exact(beta, T):
    rng = np.random.default_rng(7)
    mis, ab, n_clean, _ = run_custom(EMPTY, WeightedHistory(Intervals, T, beta), T, shadow(), uniform, rng)
    assert n_clean == math.ceil(T / 2) and ab == n_clean and mis == 0


def test_lemma3_pathwise_alg2_equals_disagreement_on_clean_rounds_under_shadow():
    for seed in range(5):
        a = run_custom(NARROW, WeightedHistory(Intervals, 400, 0.18), 400, shadow(), uniform,
                       np.random.default_rng(seed), log=True)[3]
        b = run_custom(NARROW, Disagreement(Intervals, 400), 400, shadow(), uniform,
                       np.random.default_rng(seed), log=True)[3]
        for (c1, x1, p1), (c2, x2, p2) in zip(a, b):
            assert x1 == x2
            if c1:
                assert (p1 is None) == (p2 is None)


# ---------------- B: assumptions violated one at a time ----------------
def test_B1_atoms_break_the_count_but_not_lemma3():
    T, m = 400, 20
    rng = np.random.default_rng(3)
    mis, ab, n_clean, _ = run_custom(EMPTY, WeightedHistory(Intervals, T, 0.1), T, shadow(), grid(m), rng)
    rng = np.random.default_rng(3)
    _, ab_dis, _, _ = run_custom(EMPTY, Disagreement(Intervals, T), T, shadow(), grid(m), rng)
    assert ab < n_clean          # Theorem 4's 'all ceil(T/2) clean rounds' needs no atoms
    assert ab == ab_dis <= m     # ...but Alg. 2 still behaves exactly like Disagreement


def test_B2_B3_delayed_and_partial_copies_record_table():
    T, runs, rows = 300, 10, []
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        for delay in (1, 5, 25):
            vals = []
            for seed in range(runs):
                _, ab, nc, _ = run_custom(EMPTY, WeightedHistory(Intervals, T, 0.1), T,
                                          shadow(q, delay), uniform, np.random.default_rng(seed))
                vals.append((ab, nc))
            a, nc = np.mean(vals, axis=0)
            rows.append([q, delay, round(a, 2), round(nc, 2), round(a / nc, 3)])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "replay_variants.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["copy_prob_q", "delay_D", "alg2_clean_abst_mean", "n_clean_mean", "abst_rate"])
        w.writerows(rows)
    full = [r for r in rows if r[0] == 1.0 and r[1] == 1][0]
    assert full[4] == 1.0


# ---------------- C: ReplaySafe ----------------
@pytest.mark.parametrize("clean_draw", [uniform, grid(15)], ids=["atomless", "atoms"])
def test_replaysafe_pathwise_invariance_any_mu(clean_draw):
    """Under Shadow (a replay adversary), ReplaySafe's clean-round decisions coincide with its
    decisions on the clean stream alone. Holds even with atoms: repeats never reach Alg. 2."""
    T = 400
    for seed in range(5):
        draws = np.random.default_rng(100 + seed)
        pool = [clean_draw(draws) for _ in range(T)]
        it1, it2 = iter(pool), iter(pool)
        att = run_custom(NARROW, ReplaySafe(Intervals, T, 0.18), T, shadow(), lambda r: next(it1),
                         np.random.default_rng(seed), log=True)[3]
        base = run_custom(NARROW, ReplaySafe(Intervals, T, 0.18), T, none, lambda r: next(it2),
                          np.random.default_rng(seed), log=True)[3]
        clean_att = [(x, p) for c, x, p in att if c]
        assert clean_att == [(x, p) for c, x, p in base[:len(clean_att)]]


@pytest.mark.parametrize("beta", [0.05, 0.25])
def test_prop5_mistake_bound_every_run_adaptive(beta):
    T = 300
    bound = 2 * beta / (math.log(4 / 3) + 2 * beta)
    unc = Uncertain(Intervals, 0.5)
    for seed in range(5):
        unc.reset(T, np.random.default_rng(seed))
        adv = lambda t, xs, ys, clean, rng: unc.step(t, np.array(xs), np.array(ys, dtype=int), clean)
        learner = ReplaySafe(Intervals, T, beta)
        mis, _, _, _ = run_custom(NARROW, learner, T, adv, uniform, np.random.default_rng(seed))
        assert mis <= bound * len(learner.seen)


def test_atoms_no_injection_replaysafe_vs_alg2_record():
    """Exploratory (no theorem): with atoms and NO injections, is dedup harmful?"""
    T, rows = 300, []
    for m in (5, 30, 300):
        for name, make in (("Alg2", lambda: WeightedHistory(Intervals, T, 0.1)),
                           ("ReplaySafe", lambda: ReplaySafe(Intervals, T, 0.1))):
            ab = [run_custom(NARROW, make(), T, none, grid(m), np.random.default_rng(s))[1] for s in range(15)]
            rows.append([m, name, float(np.mean(ab))])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "atoms_no_injection.csv", "w", newline="") as f:
        csv.writer(f).writerows([["grid_atoms", "learner", "clean_abst_mean"], *rows])
