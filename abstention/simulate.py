"""Run the injection-with-abstention protocol and score it.

  MisErr = mistakes on rounds where the learner predicted (clean or injected)
  AbsErr = abstentions on clean rounds only; abstaining on injected points is free
"""
import numpy as np


def run(target, learner, adversary, T, seed):
    rng = np.random.default_rng(seed)
    adversary.reset(T, rng)
    if hasattr(learner, "prepare"):
        learner.prepare(adversary)  # AbstainBoost builds its weak-learner family here
    xs, ys = np.empty(T), np.empty(T, dtype=int)
    clean = np.zeros(T, dtype=bool)
    mistake = np.zeros(T, dtype=bool)
    abstain = np.zeros(T, dtype=bool)

    for t in range(T):
        # Adaptive adversaries may see past points and which of them were clean.
        x = adversary.step(t, xs[:t], ys[:t], clean[:t])
        if x is None:
            x, clean[t] = rng.random(), True  # clean draw from mu = Uniform[0, 1]
        y_hat = learner.predict(x)
        y = target.label(x)  # clean label, even on injected rounds
        abstain[t] = y_hat is None
        mistake[t] = y_hat is not None and y_hat != y
        learner.update(x, y, y_hat)
        xs[t], ys[t] = x, y

    return {
        "mistakes": np.cumsum(mistake),
        "clean_abstentions": np.cumsum(abstain & clean),
        "n_clean": int(clean.sum()),
    }


def summarize(values):
    """Mean, standard deviation, and Monte Carlo standard error of the mean."""
    v = np.asarray(values, dtype=float)
    sd = v.std(ddof=1) if v.size > 1 else 0.0
    return v.mean(), sd, sd / np.sqrt(v.size)
