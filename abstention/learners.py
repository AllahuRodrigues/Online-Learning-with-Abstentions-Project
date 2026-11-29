"""Learners for sequential prediction with abstention.

Every learner has the same two-step interface, matching the protocol:
    predict(x) -> 0, 1, or None (abstain)
    update(x, y, y_hat)        y is always revealed (full feedback)

Papers:
  GHMS23 = Goel, Hanneke, Moran, Shetty (NeurIPS 2023), arXiv 2306.13119 v2
  BEGNY26 = Blanchard, Edelman, Goel, Narayanan, Yu (2026), arXiv 2611.28579
"""
import numpy as np

ABSTAIN = None


class _Data:
    """Labeled points seen so far. Preallocated so each append is O(1)."""

    def __init__(self, T):
        self._x, self._y, self.n = np.empty(T), np.empty(T, dtype=int), 0

    def add(self, x, y):
        self._x[self.n], self._y[self.n] = x, y
        self.n += 1

    @property
    def xs(self):
        return self._x[:self.n]

    @property
    def ys(self):
        return self._y[:self.n]

    def plus(self, x, y):
        """The data with one hypothetical point appended (the 'x -> y' branch)."""
        return np.append(self.xs, x), np.append(self.ys, y)


def forced_label(cls, data, x):
    """The label every consistent hypothesis agrees on, or None if x is in the
    disagreement region (both labels are still possible)."""
    ok0 = cls.realizable(*data.plus(x, 0))
    ok1 = cls.realizable(*data.plus(x, 1))
    return None if ok0 and ok1 else int(ok1)


class Learner:
    name = "learner"

    def __init__(self, cls, T):
        self.cls, self.data = cls, _Data(T)

    def update(self, x, y, y_hat):
        self.data.add(x, y)


class ERM(Learner):
    """Baseline that never abstains: predicts with one consistent hypothesis.
    Fine on i.i.d. data, but injected points near the boundary fool it every time."""
    name = "ERM (no abstain)"

    def predict(self, x):
        # Forced label first: in floating point the midpoint rule alone can contradict
        # data once the gap shrinks below machine precision.
        label = forced_label(self.cls, self.data, x)
        return label if label is not None else self.cls.erm_label(self.data.xs, self.data.ys, x)


class Disagreement(Learner):
    """GHMS23 Sec. 4: predict only when the label is certain, abstain otherwise.
    Never makes a mistake; its cost is abstentions."""
    name = "Disagreement"

    def predict(self, x):
        return forced_label(self.cls, self.data, x)


class GoelKnownMu(Learner):
    """GHMS23 Algorithm 1 (known mu). Works level by level, k = d, ..., 1.

    At level k it abstains only if BOTH labels keep rho_k large (>= 0.6 rho_k);
    otherwise it predicts the label keeping rho_k larger, so a mistake cuts
    rho_k by at least 0.6. Once rho_k <= T^-k it drops a level. Level 0 is the
    plain disagreement learner, which is safe once rho_1 <= 1/T.

    Two deliberate deviations from the printed pseudocode (see project notes):
    the level drop is a while-loop, and level 1 uses the rho rule before level 0.
    """
    name = "Goel Alg.1 (known mu)"

    def __init__(self, cls, T):
        super().__init__(cls, T)
        self.T, self.k = T, cls.vc_dim
        self._drop_levels()

    def _drop_levels(self):
        # while, not if: several levels may already be below their threshold
        while self.k >= 1 and self.cls.rho(self.data.xs, self.data.ys, self.k) <= self.T ** -self.k:
            self.k -= 1

    def predict(self, x):
        if self.k == 0:
            return forced_label(self.cls, self.data, x)
        rho = self.cls.rho
        r = rho(self.data.xs, self.data.ys, self.k)
        r0, r1 = rho(*self.data.plus(x, 0), self.k), rho(*self.data.plus(x, 1), self.k)
        if min(r0, r1) >= 0.6 * r:
            return ABSTAIN
        return int(r1 > r0)

    def update(self, x, y, y_hat):
        super().update(x, y, y_hat)
        self._drop_levels()


class WeightedKnownMu(Learner):
    """BEGNY26 Algorithm 1 (known mu). Uses all levels at once through the potential
    Theta(V) = sum_k beta^k rho_k(V), which lies in [1, (1+beta)^d].

    A mistake moves V to a branch with Theta <= 3/4 Theta, so mistakes <= d log(1+beta)/log(4/3).
    Larger beta: fewer abstentions (<= 2T/beta in expectation), more mistakes.
    The version space is only updated on mistakes, exactly as in the paper.
    """

    def __init__(self, cls, T, beta):
        super().__init__(cls, T)
        self.beta = beta
        self.name = f"Weighted known-mu (beta={beta:g})"

    def _theta(self, xs, ys):
        return sum(self.beta ** k * self.cls.rho(xs, ys, k) for k in range(self.cls.vc_dim + 1))

    def predict(self, x):
        p0, p1 = self._theta(*self.data.plus(x, 0)), self._theta(*self.data.plus(x, 1))
        if min(p0, p1) > 0.75 * self._theta(self.data.xs, self.data.ys):
            return ABSTAIN
        return int(p1 > p0)

    def update(self, x, y, y_hat):
        if y_hat is not ABSTAIN and y_hat != y:
            self.data.add(x, y)


class GoelVC1(Learner):
    """GHMS23 Algorithm 2 (unknown mu), thresholds only (VC dimension 1).

    Reference function f = 0 (theta at the right end), so "disagreeing with f"
    means label 1. On an ambiguous x it predicts 0 only if at least `a` past
    points would be resolved by a mistake there (a0 >= a); otherwise it abstains.
    Guarantees: mistakes <= 2T/a (deterministic), E[abstentions] <= a log T.
    """

    def __init__(self, cls, T, a):
        super().__init__(cls, T)
        self.a = a
        self.name = f"Goel Alg.2 VC1 (a={a:.0f})"

    def predict(self, x):
        label = forced_label(self.cls, self.data, x)
        if label is not None:
            return label
        xs, ys = self.data.xs, self.data.ys
        pos = np.sort(xs[ys == 1])
        p1 = pos[0] if pos.size > 0 else np.inf
        p2 = pos[1] if pos.size > 1 else np.inf
        # hi = smallest positive once this point itself is left out (leave-one-out).
        hi = np.where((ys == 1) & (xs == p1), p2, p1)
        # Gamma for the branch x -> 0: past points still ambiguous between x and hi.
        a0 = np.unique(xs[(xs > x) & (xs < hi)]).size
        return 0 if a0 >= self.a else ABSTAIN


class WeightedHistory(Learner):
    """BEGNY26 Algorithm 2 (unknown mu, oblivious adversary).

    Replaces the unknown rho_k with a deterministic count over the history:
    every subset U of past points that is still shattered (labels outside U
    enforced) adds prod_{u in U} lambda_u. It is a count, not an estimate,
    so injected duplicates cannot dilute it.

    lambda_u = beta * (1 + age * beta / d) weights older points more, pushing
    the learner to resolve old ambiguities first. Same 3/4 rule as Algorithm 1.
    Mistakes <= 2 beta T / (log(4/3) + 2 beta) on every run; E[abstentions] ~ d/beta.
    """

    def __init__(self, cls, T, beta, age_weighted=True):
        super().__init__(cls, T)
        self.beta, self.age_weighted = beta, age_weighted
        self.name = f"Weighted history (beta={beta:.3g})"

    def potential(self, xs, ys):
        if not self.cls.realizable(xs, ys):
            return 0.0
        now = len(xs)  # point u (1-based) has age now - u
        age = now - np.arange(1, now + 1)
        lam = self.beta * (1 + age * self.beta / self.cls.vc_dim) if self.age_weighted \
            else np.full(len(xs), self.beta)
        singles, pairs = self.cls.shattered_sets(xs, ys)
        # 1 for the empty set, then all shattered singletons and pairs (VC <= 2 here).
        return 1.0 + lam[singles].sum() + (lam[pairs[:, 0]] * lam[pairs[:, 1]]).sum()

    def predict(self, x):
        p0, p1 = self.potential(*self.data.plus(x, 0)), self.potential(*self.data.plus(x, 1))
        if min(p0, p1) > 0.75 * self.potential(self.data.xs, self.data.ys):
            return ABSTAIN
        return int(p1 > p0)


class ReplaySafe(Learner):
    """Ours. Algorithm 2 run on first occurrences only.

    An exact repeat gets its remembered label: labels are clean, so that answer is
    always right and never an abstention. Only new inputs reach Algorithm 2, whose
    ages then count distinct inputs. So Algorithm 2 sees the stream with every
    repeat deleted, which is what lets its guarantees carry over (docs/results.md).
    """

    def __init__(self, cls, T, beta):
        self.inner, self.seen = WeightedHistory(cls, T, beta), {}
        self.name = f"Replay-safe Alg. 2 (beta={beta:.3g})"

    def predict(self, x):
        return self.seen[x] if x in self.seen else self.inner.predict(x)

    def update(self, x, y, y_hat):
        if x not in self.seen:
            self.seen[x] = y
            self.inner.update(x, y, y_hat)
