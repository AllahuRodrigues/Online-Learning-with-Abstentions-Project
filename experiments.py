"""Run every (class, adversary, learner) configuration and save the results.

    python experiments.py --T 1000 --runs 20

Outputs in results/:
  summary.csv                    mean / SD / MCSE of MisErr, AbsErr, clean-abstention rate
  frontier_<class>_<adv>.png     MisErr vs AbsErr, one point per learner (the tradeoff)
  cumulative_<class>_<adv>.png   errors over time for one run
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt

from abstention.adversaries import Bisection, Boundary, Flood, NoInjection
from abstention.classes import Intervals, Thresholds
from abstention.learners import (ERM, Disagreement, GoelKnownMu, GoelVC1,
                                 WeightedHistory, WeightedKnownMu)
from abstention.simulate import run, summarize

ALPHAS = (0.25, 0.5, 0.75)  # tradeoff exponent: target MisErr ~ T^a, AbsErr ~ T^(1-a)


def learners(cls, T):
    """Factories, so every run starts from a fresh learner."""
    makers = [lambda: ERM(cls, T), lambda: Disagreement(cls, T), lambda: GoelKnownMu(cls, T)]
    makers += [lambda b=b: WeightedKnownMu(cls, T, b) for b in (4.0, float(T))]
    # beta ~ T^(a-1) gives MisErr ~ T^a and AbsErr ~ T^(1-a); Thm 4.1 needs beta <= 1/4.
    makers += [lambda a=a: WeightedHistory(cls, T, min(0.25, T ** (a - 1))) for a in ALPHAS]
    if cls is Thresholds:  # Goel's unknown-mu algorithm is only analyzed for VC dimension 1
        # One setting is enough: on thresholds its count a0 is at most 1, so it acts as Disagreement.
        makers += [lambda: GoelVC1(cls, T, T ** 0.5)]
    return makers


def settings():
    # Off-center: at 0.5, "predict the larger side" would be right by symmetry alone.
    th = Thresholds(0.3)
    # A narrow interval: clean positives are rare, which is what makes abstaining costly.
    iv = Intervals(0.5, 0.51)
    yield Thresholds, th, [NoInjection(), Boundary(0.5, [th.theta], 0.25), Bisection(0.5)]
    yield Intervals, iv, [NoInjection(), Boundary(0.5, [iv.a, iv.b], (iv.b - iv.a) / 2),
                          Flood(0.5, 0.25)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rows = []
    for cls, target, advs in settings():
        for adv in advs:
            points, curves = [], []
            for make in learners(cls, args.T):
                runs = [run(target, make(), adv, args.T, seed) for seed in range(args.runs)]
                mis = [r["mistakes"][-1] for r in runs]
                abst = [r["clean_abstentions"][-1] for r in runs]
                rate = [r["clean_abstentions"][-1] / max(r["n_clean"], 1) for r in runs]
                name = make().name
                (m, m_sd, m_se), (a, a_sd, a_se), (r_, _, _) = map(summarize, (mis, abst, rate))
                rows.append([cls.__name__, adv.name, name, args.T, args.runs,
                             m, m_sd, m_se, a, a_sd, a_se, r_])
                points.append((name, m, a))
                curves.append((name, runs[0]))
                print(f"{cls.__name__:10s} {adv.name:28s} {name:32s} Mis={m:7.1f}  Abs={a:7.1f}")
            tag = f"{cls.__name__}_{adv.name.split()[0]}"
            plot_frontier(points, f"{cls.__name__}, {adv.name}, T={args.T}", out / f"frontier_{tag}.png")
            plot_cumulative(curves, f"{cls.__name__}, {adv.name}, one run", out / f"cumulative_{tag}.png")

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "adversary", "learner", "T", "runs", "mis_mean", "mis_sd", "mis_mcse",
                    "abs_mean", "abs_sd", "abs_mcse", "clean_abs_rate"])
        w.writerows(rows)


def plot_frontier(points, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, m, a in points:
        # +1 so learners with zero errors still show up on log axes
        ax.scatter(a + 1, m + 1)
        ax.annotate(name, (a + 1, m + 1), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xscale="log", yscale="log", xlabel="clean abstentions + 1", ylabel="mistakes + 1", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cumulative(curves, title, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for name, r in curves:
        ax1.plot(r["mistakes"], label=name)
        ax2.plot(r["clean_abstentions"], label=name)
    ax1.set(xlabel="round t", ylabel="mistakes so far")
    ax2.set(xlabel="round t", ylabel="clean abstentions so far")
    ax2.legend(fontsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
