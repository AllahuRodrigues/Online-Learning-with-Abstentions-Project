"""Adversaries decide, each round, whether to inject a point and which one.

Oblivious adversaries fix everything in `reset` (before seeing anything),
matching Definition 1 of Yu-Blanchard. The adaptive one looks at the history.
Labels are always clean: the simulator labels every point with f*.
"""
import numpy as np


class Adversary:
    name = "adversary"
    adaptive = False

    def reset(self, T, rng):
        pass

    def step(self, t, xs, ys, clean):
        """Return the injected point, or None to let a clean point x ~ mu through."""
        return None


class NoInjection(Adversary):
    """Pure i.i.d. stream: the sanity check where every abstention is charged."""
    name = "none"

    def reset(self, T, rng):
        self.corrupt = np.zeros(T, dtype=bool)


class Boundary(Adversary):
    """Oblivious. Injects points ever closer to the target's decision boundaries,
    alternating sides. This is where a non-abstaining learner is least sure."""

    def __init__(self, p, boundaries, scale):
        self.p, self.boundaries, self.scale = p, boundaries, scale
        self.name = f"boundary (p={p})"

    def reset(self, T, rng):
        self.corrupt = rng.random(T) < self.p  # times fixed in advance
        self.count = 0

    def step(self, t, xs, ys, clean):
        if not self.corrupt[t]:
            return None
        c = self.count
        self.count += 1
        b = self.boundaries[c % len(self.boundaries)]
        side = 1 if (c // len(self.boundaries)) % 2 == 0 else -1
        j = 1 + (c // (2 * len(self.boundaries))) % 40  # cap the depth to stay above float precision
        return float(np.clip(b + side * self.scale * 2.0 ** -j, 0.0, 1.0))


class Flood(Adversary):
    """Oblivious. Repeats one fixed point. Duplicates add no information, but they
    break normalized leave-out estimates; BEGNY26 Sec. 4.1 uses this as the warning example."""

    def __init__(self, p, point):
        self.p, self.point = p, point
        self.name = f"flood (p={p})"

    def reset(self, T, rng):
        self.corrupt = rng.random(T) < self.p

    def step(self, t, xs, ys, clean):
        return self.point if self.corrupt[t] else None


class Bisection(Adversary):
    """Adaptive, thresholds only. Injects the midpoint of the current version-space
    gap: the lecture-9 argument that thresholds have infinite Littlestone dimension."""
    adaptive = True

    def __init__(self, p):
        self.p = p
        self.name = f"bisection (p={p}, adaptive)"

    def reset(self, T, rng):
        self.corrupt = rng.random(T) < self.p

    def step(self, t, xs, ys, clean):
        if not self.corrupt[t]:
            return None
        neg, pos = xs[ys == 0], xs[ys == 1]
        lo = neg.max() if neg.size else 0.0
        hi = pos.min() if pos.size else 1.0
        return (lo + hi) / 2


class Shadow(Adversary):
    """Adaptive. Right after each clean point, injects an exact copy of it.

    Copies carry no new information, but in the history potential of BEGNY26
    Algorithm 2 a duplicated point can never be flipped alone, so it stops counting
    as shattered. The potential stays near 1 and the learner keeps abstaining on clean
    points. Their guarantee is for oblivious adversaries only, and this one needs
    to see which past points were clean.
    """
    adaptive = True

    def __init__(self, jitter=0.0):
        # jitter > 0 injects a near-copy instead, to test whether exact repeats are what matters.
        self.jitter = jitter
        self.name = "shadow (adaptive)" if jitter == 0 else f"near-shadow (adaptive, {jitter:g})"

    def step(self, t, xs, ys, clean):
        if t > 0 and clean[-1]:
            return float(xs[-1]) + self.jitter
        return None


class RandomInjection(Adversary):
    """Oblivious. Uniform random points at random times: noise, not a targeted attack."""

    def __init__(self, p):
        self.p = p
        self.name = f"random (p={p})"

    def reset(self, T, rng):
        self.corrupt = rng.random(T) < self.p
        self.points = rng.random(T)

    def step(self, t, xs, ys, clean):
        return float(self.points[t]) if self.corrupt[t] else None


class Uncertain(Adversary):
    """Adaptive. With probability p, injects a random point whose label is still
    undetermined by the history: where any learner must guess or abstain.
    Unlike Shadow, every injection is new information, so dedup does not neutralize it."""
    adaptive = True

    def __init__(self, cls, p, tries=50):
        self.cls, self.p, self.tries = cls, p, tries
        self.name = f"uncertain (p={p}, adaptive)"

    def reset(self, T, rng):
        # Own stream, so a variable number of rejection draws never shifts the clean draws.
        self.rng = np.random.default_rng(rng.integers(2 ** 32))
        self.corrupt = self.rng.random(T) < self.p

    def step(self, t, xs, ys, clean):
        if not self.corrupt[t]:
            return None
        for _ in range(self.tries):  # rejection sampling from the disagreement region
            x = self.rng.random()
            if all(self.cls.realizable(np.append(xs, x), np.append(ys, b)) for b in (0, 1)):
                return float(x)
        return None  # region too small to hit: let a clean point through
