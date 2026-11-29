"""AbstainBoost (Yu & Blanchard, COLT 2026; arXiv 2602.17918 v2, Algorithms 1, 3-6).

Idea: we cannot tell clean rounds from injected ones, so run many weak learners,
each betting that a particular set of rounds was clean and using those points as
an i.i.d. sample to estimate shattering probabilities. Boosting then combines them
so the result is nearly as good as the best weak learner on BOTH errors.

The paper enumerates every subset of up to mN rounds, which is astronomically many.
Here the family of subsets is a parameter: that is exactly the open question of
how small a family suffices. Constants (m, group size, eps, M, s_max) are also ours;
the paper's (N = 2000 d^2 / eps, ...) make the guarantee vacuous below T ~ 1e10.

One deliberate simplification: weak learners abstain on their own sample rounds
instead of guessing labels z there. With full feedback z is only used to predict on
those rounds, so dropping it costs at most |subset| clean abstentions.
"""
import numpy as np

from .learners import ABSTAIN, _Data, forced_label

NONE = -1  # "abstain" inside integer recommendation arrays


class WeakLearner:
    """Yu-Blanchard Algorithm 3 (update = always, the oblivious version)."""

    def __init__(self, cls, T, times, m, eps):
        self.cls, self.times, self.m, self.eps = cls, set(int(t) for t in times), m, eps
        self.last = max(self.times)
        self.sample, self.groups = [], None
        self.data = _Data(T)  # version space starts at F after the sample ends (line 2)
        self.done_estimating = False

    def _rho(self, xs, ys, k):
        # Median of per-group U-statistics: a few bad groups can't move it (Lugosi-Mendelson).
        return float(np.median([self.cls.rho_hat(xs, ys, g, k) for g in self.groups]))

    def predict(self, t, x):
        if t <= self.last:
            if t in self.times:
                self.sample.append(x)
            return ABSTAIN
        if self.groups is None:
            size = len(self.sample) // self.m
            self.groups = [np.array(self.sample[i * size:(i + 1) * size]) for i in range(self.m)]

        xs, ys = self.data.xs, self.data.ys
        if not self.done_estimating and self._rho(xs, ys, 1) <= self.eps:
            self.done_estimating = True  # rho_1 only shrinks, so this phase never returns
        if self.done_estimating:
            return forced_label(self.cls, self.data, x)  # lines 12-13: pure disagreement

        # Line 5: deepest level k whose estimated rho_k is not negligible next to rho_{k-1}.
        rhos, k = [1.0], 0
        for level in range(1, self.cls.vc_dim + 1):
            rhos.append(self._rho(xs, ys, level))
            if rhos[level] <= self.eps * rhos[level - 1]:
                break
            k = level
        r0, r1 = (self._rho(*self.data.plus(x, b), k) for b in (0, 1))
        if min(r0, r1) >= 0.9 * rhos[k]:
            return ABSTAIN
        return int(r1 > r0)

    def update(self, t, x, y):
        if t > self.last:
            self.data.add(x, y)


class _Delete:
    """Algorithm 4: ignore each expert's first s predictions, then majority vote
    if at least C experts are left, otherwise abstain."""

    def __init__(self, L, s, C):
        self.s, self.C, self.count = s, C, np.zeros(L, dtype=int)

    def predict(self, z):
        live = (z != NONE) & (self.count >= self.s)
        self.count += z != NONE  # counts predictions strictly before the next round
        if live.sum() < self.C:
            return ABSTAIN
        return int(np.sum(z[live] == 1) > np.sum(z[live] == 0))


class _Aggregate:
    """Algorithm 5: weighted majority over deletion levels s = 0..s_max.
    Some s is good (Lemma 12) but we do not know which, so learn it online."""

    def __init__(self, L, s_max, C):
        self.deletes = [_Delete(L, s, C) for s in range(s_max + 1)]
        self.w = np.ones(s_max + 1)
        self.last = None

    def predict(self, z):
        preds = [d.predict(z) for d in self.deletes]
        if any(p is ABSTAIN for p in preds):
            self.last = None
            return ABSTAIN
        self.last = np.array(preds)
        return int(self.w[self.last == 1].sum() > self.w[self.last == 0].sum())

    def update(self, y):
        if self.last is not None:
            self.w[self.last != y] /= 2


class Boosting:
    """Algorithm 6. Layer j handles rounds where between L/2^j and L/2^(j-1) experts speak.
    Each layer may delete at most s_max predictions per expert, which is what bounds
    the extra abstentions by s_max * (#layers) (Theorem 8)."""

    def __init__(self, L, s_max, M):
        self.L, self.M = L, M
        self.n_layers = int(np.floor(np.log2(L))) + 1
        self.layers = [_Aggregate(L, s_max, L / 2 ** j) for j in range(1, self.n_layers + 1)]
        self.budget = np.full((L, self.n_layers), s_max)
        self.mistakes = np.zeros(L, dtype=int)

    def predict(self, rec):
        z = np.where(self.mistakes >= self.M, NONE, rec)  # drop experts with M mistakes
        self.called, n = [], np.sum(z != NONE)
        while n > 0:
            j = int(np.floor(np.log2(self.L / n)))  # 0-based layer with n in (L/2^(j+1), L/2^j]
            y = self.layers[j].predict(z)
            self.called.append(j)
            spend = (z != NONE) & (self.budget[:, j] > 0)
            z = np.where(spend, NONE, z)
            self.budget[spend, j] -= 1
            if y is not ABSTAIN:
                return y
            n = np.sum(z != NONE)
        return ABSTAIN

    def update(self, rec, y):
        for j in self.called:
            self.layers[j].update(y)
        self.mistakes += (rec != NONE) & (rec != y)


class AbstainBoost:
    """Runs every weak learner on the stream and lets Boosting decide.

    `family(T, rng, adversary)` returns the list of subsets of rounds (1-based).
    Passing the adversary lets the oracle family cheat by reading the clean rounds;
    every other family ignores it.
    """

    def __init__(self, cls, T, family, m=4, eps=0.02, s_max=5, M=8, name="AbstainBoost", seed=0):
        self.cls, self.T, self.family = cls, T, family
        self.m, self.eps, self.s_max, self.M = m, eps, s_max, M
        self.rng, self.name, self.t = np.random.default_rng(seed), name, 0

    def prepare(self, adversary):
        subsets = self.family(self.T, self.rng, adversary)
        self.weak = [WeakLearner(self.cls, self.T, s, self.m, self.eps) for s in subsets]
        self.boost = Boosting(len(self.weak), self.s_max, self.M)

    def predict(self, x):
        self.t += 1
        self.rec = np.array([NONE if (p := w.predict(self.t, x)) is ABSTAIN else p
                             for w in self.weak])
        return self.boost.predict(self.rec)

    def update(self, x, y, y_hat):
        for w in self.weak:
            w.update(self.t, x, y)
        self.boost.update(self.rec, y)


# ---- families of subsets: how many weak learners, and which rounds they trust ----

def oracle_family(size, decoys):
    """Cheating benchmark: the true first `size` clean rounds plus random decoys.
    Shows the best AbstainBoost can do if the right weak learner is in the family."""
    def family(T, rng, adversary):
        clean = 1 + np.flatnonzero(~adversary.corrupt)
        subsets = [clean[:size]]
        subsets += [np.sort(rng.choice(np.arange(1, T // 2), size, replace=False)) for _ in range(decoys)]
        return subsets
    return family


def window_family(size, step):
    """Contiguous blocks of rounds. Polynomially many, but a block is all-clean only
    with probability (1 - p)^size when each round is corrupted with probability p."""
    def family(T, rng, adversary):
        return [np.arange(s, s + size) for s in range(1, T // 2, step)]
    return family


def random_family(size, count, horizon_frac=0.5):
    """`count` random subsets of the first part of the stream."""
    def family(T, rng, adversary):
        pool = np.arange(1, int(T * horizon_frac))
        return [np.sort(rng.choice(pool, size, replace=False)) for _ in range(count)]
    return family
