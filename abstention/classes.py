"""Hypothesis classes on X = [0, 1], with clean distribution mu = Uniform[0, 1].

An instance of a class is the target f*. The other methods take labeled
data (xs, ys) as numpy arrays and answer the questions the algorithms ask:

  realizable(xs, ys)       does some f in F agree with all of this data?
  rho(xs, ys, k)           k-shattering probability of the version space under mu
  shattered_sets(xs, ys)   which subsets of the history are shattered
                           (needed for the unknown-mu potential of BEGNY 2026)
"""
import numpy as np

_NO_PAIRS = np.empty((0, 2), dtype=int)


def _distinct(xs, ys):
    """Sorted distinct points, their labels, the history index of each, and multiplicity."""
    vals, first, counts = np.unique(xs, return_index=True, return_counts=True)
    return vals, ys[first], first, counts


class Thresholds:
    """f(x) = 1[x >= theta]. VC dimension 1, but infinite Littlestone dimension,
    so without abstention an adversary can force a mistake every round."""

    vc_dim = 1

    def __init__(self, theta=0.5):
        self.theta = theta

    def label(self, x):
        return int(x >= self.theta)

    @staticmethod
    def realizable(xs, ys):
        neg, pos = xs[ys == 0], xs[ys == 1]
        return neg.size == 0 or pos.size == 0 or neg.max() < pos.min()

    @staticmethod
    def _gap(xs, ys):
        # Version space = thresholds in (largest negative, smallest positive].
        neg, pos = xs[ys == 0], xs[ys == 1]
        lo = neg.max() if neg.size else 0.0
        hi = pos.min() if pos.size else 1.0
        return lo, hi

    @classmethod
    def erm_label(cls, xs, ys, x):
        # One fixed consistent hypothesis: threshold in the middle of the gap.
        lo, hi = cls._gap(xs, ys)
        return int(x >= (lo + hi) / 2)

    @classmethod
    def rho(cls, xs, ys, k):
        if not cls.realizable(xs, ys):
            return 0.0  # empty version space shatters nothing
        if k == 0:
            return 1.0
        if k >= 2:
            return 0.0  # VC dimension 1: no pair is ever shattered
        lo, hi = cls._gap(xs, ys)
        return hi - lo  # a fresh point is ambiguous iff it lands in the gap

    @classmethod
    def rho_hat(cls, xs, ys, sample, k):
        """U-statistic estimate of rho_k from a sample of clean points (Yu-Blanchard Sec. 4):
        the fraction of k-subsets of the sample shattered by the version space."""
        if not cls.realizable(xs, ys):
            return 0.0
        if k == 0:
            return 1.0
        if k >= 2:
            return 0.0
        lo, hi = cls._gap(xs, ys)
        return float(np.mean((sample > lo) & (sample < hi)))

    @staticmethod
    def shattered_sets(xs, ys):
        """Index sets U of the history that stay free once all other labels are enforced.
        For thresholds only the largest negative and smallest positive can be flipped."""
        vals, labels, first, counts = _distinct(xs, ys)
        a = np.searchsorted(labels, 1)  # labels are sorted 0...0 1...1 when realizable
        singles = [first[j] for j in (a - 1, a)
                   if 0 <= j < len(vals) and counts[j] == 1]  # duplicates pin the label
        return np.array(singles, dtype=int), _NO_PAIRS


class Intervals:
    """f(x) = 1[a <= x <= b], including the empty interval. VC dimension 2 and
    infinite star number, so the plain disagreement learner can abstain a lot."""

    vc_dim = 2

    def __init__(self, a=0.5, b=0.52):
        self.a, self.b = a, b

    def label(self, x):
        return int(self.a <= x <= self.b)

    @staticmethod
    def realizable(xs, ys):
        pos = xs[ys == 1]
        if pos.size == 0:
            return True  # the empty interval fits any all-negative data
        neg = xs[ys == 0]
        return not np.any((neg >= pos.min()) & (neg <= pos.max()))

    @staticmethod
    def erm_label(xs, ys, x):
        # Closure: the smallest interval containing every positive seen.
        pos = xs[ys == 1]
        return int(pos.size > 0 and pos.min() <= x <= pos.max())

    @classmethod
    def rho(cls, xs, ys, k):
        if not cls.realizable(xs, ys):
            return 0.0
        if k == 0:
            return 1.0
        if k >= 3:
            return 0.0
        neg, pos = np.sort(xs[ys == 0]), xs[ys == 1]
        if pos.size:
            # Endpoints move independently in the left gap (L, pmin) and right gap (pmax, R).
            pmin, pmax = pos.min(), pos.max()
            left, right = neg[neg < pmin], neg[neg > pmax]
            g_left = pmin - (left.max() if left.size else 0.0)
            g_right = (right.min() if right.size else 1.0) - pmax
            # Two points are shattered iff one sits in each gap (same gap forces monotone labels).
            return g_left + g_right if k == 1 else 2 * g_left * g_right
        # No positives yet: any interval avoiding the negatives, i.e. inside one gap between them.
        gaps = np.diff(np.concatenate(([0.0], neg, [1.0])))
        return 1.0 if k == 1 else float(np.sum(gaps ** 2))

    @classmethod
    def rho_hat(cls, xs, ys, sample, k):
        """Sample version of rho: same geometry, but counting sample points instead of length."""
        if not cls.realizable(xs, ys):
            return 0.0
        if k == 0:
            return 1.0
        n = len(sample)
        if k >= 3 or n < k:
            return 0.0
        pairs = n * (n - 1) / 2
        neg, pos = np.sort(xs[ys == 0]), xs[ys == 1]
        if pos.size:
            pmin, pmax = pos.min(), pos.max()
            left, right = neg[neg < pmin], neg[neg > pmax]
            lo, hi = (left.max() if left.size else 0.0), (right.min() if right.size else 1.0)
            n_left = np.sum((sample > lo) & (sample < pmin))
            n_right = np.sum((sample > pmax) & (sample < hi))
            return (n_left + n_right) / n if k == 1 else n_left * n_right / pairs
        free = sample[~np.isin(sample, neg)]
        if k == 1:
            return free.size / n
        per_gap = np.bincount(np.searchsorted(neg, free))
        return float(np.sum(per_gap * (per_gap - 1) / 2) / pairs)

    @staticmethod
    def shattered_sets(xs, ys):
        vals, labels, first, counts = _distinct(xs, ys)
        m, free = len(vals), counts == 1
        pos = np.flatnonzero(labels == 1)
        if pos.size == 0:
            # Any single negative can flip to 1 alone; two can both be 1 only if adjacent.
            adjacent = np.flatnonzero(free[:-1] & free[1:])
            return first[free], np.stack([first[adjacent], first[adjacent + 1]], axis=1)

        # With positives, only the block ends and their outer neighbours can flip
        # while keeping the positives contiguous.
        a, b = pos[0], pos[-1]
        cands = sorted({j for j in (a - 1, a, b, b + 1) if 0 <= j < m and free[j]})

        def contiguous(lab):
            p = np.flatnonzero(lab)
            return p.size == 0 or p[-1] - p[0] + 1 == p.size

        pairs = []
        for n, i in enumerate(cands):
            for j in cands[n + 1:]:
                lab = labels.copy()
                if all(contiguous(_set(lab, i, j, bi, bj))
                       for bi, bj in ((0, 0), (0, 1), (1, 0), (1, 1))):
                    pairs.append((first[i], first[j]))
        singles = np.array([first[j] for j in cands], dtype=int)
        return singles, np.array(pairs, dtype=int).reshape(-1, 2)


def _set(lab, i, j, bi, bj):
    lab[i], lab[j] = bi, bj
    return lab
