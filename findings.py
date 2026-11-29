"""Studies that go past the papers' own experiments (none of the four papers has any).

    python findings.py --runs 30          (all studies, about 20-30 minutes)
    python findings.py --only attack      (one study)

  attack    Theorem 1 in pictures: the Shadow adversary vs Algorithm 2 and ReplaySafe,
            abstentions vs T on the all-zero target where the effect is exact.
  table     A nonconstant target under six adversaries, so both errors are exercised.
  boost     AbstainBoost with small weak-learner families vs Algorithm 2.
  scaling   Measured exponents of MisErr and AbsErr in T, against the T^a / T^(1-a) theory.
  runtime   Seconds per run as T grows.

Outputs: results/findings/findings.csv and one PNG per plotted study.
See docs/results.md for the statements and proofs these experiments check.
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from abstention.abstainboost import AbstainBoost, oracle_family, random_family, window_family
from abstention.adversaries import Boundary, NoInjection, RandomInjection, Shadow, Uncertain
from abstention.classes import Intervals
from abstention.learners import ERM, Disagreement, ReplaySafe, WeightedHistory
from abstention.simulate import run, summarize

EMPTY = Intervals(1.0, 0.0)     # f* = empty interval: all labels 0, where Theorem 1 is exact
NARROW = Intervals(0.5, 0.505)  # rare positives: both mistakes and abstentions happen
OUT = Path("results/findings")


def stats(target, make, adv, T, runs):
    rs = [run(target, make(), adv, T, seed) for seed in range(runs)]
    mis = summarize([r["mistakes"][-1] for r in rs])
    ab = summarize([r["clean_abstentions"][-1] for r in rs])
    return mis, ab, float(np.mean([r["n_clean"] for r in rs]))


def row(study, setting, name, T, mis, ab, n_clean):
    return [study, setting, name, T, *mis, *ab, n_clean]


def attack(runs):
    Ts, beta, rows = [250, 500, 1000, 2000], 0.1, []
    learners = {
        "Disagreement": lambda T: Disagreement(Intervals, T),
        "Alg. 2 (BEGNY26)": lambda T: WeightedHistory(Intervals, T, beta),
        "Replay-safe Alg. 2 (ours)": lambda T: ReplaySafe(Intervals, T, beta),
    }
    advs = [NoInjection(), Shadow(), Shadow(jitter=1e-9)]
    fig, axes = plt.subplots(1, len(advs), figsize=(13, 4), sharey=True)
    for ax, adv in zip(axes, advs):
        for name, make in learners.items():
            ys = []
            for T in Ts:
                mis, ab, n_clean = stats(EMPTY, lambda: make(T), adv, T, runs)
                rows.append(row("attack", adv.name, name, T, mis, ab, n_clean))
                ys.append(ab[0] + 1)
            ax.plot(Ts, ys, "o-", label=name)
        ax.set(xscale="log", yscale="log", title=adv.name, xlabel="T")
    axes[0].set_ylabel("clean abstentions + 1")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"All-zero target on intervals, beta = {beta}, {runs} runs")
    fig.tight_layout()
    fig.savefig(OUT / "attack.png", dpi=150)
    return rows


def table(runs):
    T, rows = 1000, []
    learners = {
        "ERM (no abstain)": lambda: ERM(Intervals, T),
        "Disagreement": lambda: Disagreement(Intervals, T),
        "Alg. 2, beta=0.03": lambda: WeightedHistory(Intervals, T, 0.03),
        "Alg. 2, beta=0.18": lambda: WeightedHistory(Intervals, T, 0.18),
        "Replay-safe, beta=0.03": lambda: ReplaySafe(Intervals, T, 0.03),
        "Replay-safe, beta=0.18": lambda: ReplaySafe(Intervals, T, 0.18),
    }
    advs = [NoInjection(), RandomInjection(0.5), Boundary(0.5, [NARROW.a, NARROW.b], 0.0025),
            Shadow(), Shadow(jitter=1e-9), Uncertain(Intervals, 0.5)]
    for adv in advs:
        for name, make in learners.items():
            rows.append(row("table", adv.name, name, T, *stats(NARROW, make, adv, T, runs)))
    return rows


def boost(runs):
    T, rows = 1000, []
    adv = Boundary(0.5, [NARROW.a, NARROW.b], (NARROW.b - NARROW.a) / 2)
    makers = {
        "Alg. 2 (BEGNY26), beta=0.18": lambda: WeightedHistory(Intervals, T, 0.18),
        # Privileged-information diagnostic, not a real competitor: it is told the clean rounds.
        "AbstainBoost, oracle + 10 decoys (L=11)": lambda: AbstainBoost(Intervals, T, oracle_family(40, 10)),
        "AbstainBoost, windows (L=25)": lambda: AbstainBoost(Intervals, T, window_family(40, 20)),
        "AbstainBoost, random subsets (L=25)": lambda: AbstainBoost(Intervals, T, random_family(40, 25)),
    }
    for name, make in makers.items():
        rows.append(row("boost", adv.name, name, T, *stats(NARROW, make, adv, T, runs)))
    return rows


def scaling(runs):
    Ts, rows = [250, 500, 1000, 2000], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for target, tname, ax in ((EMPTY, "all-zero target", axes[0]), (NARROW, "narrow interval", axes[1])):
        for alpha in (0.25, 0.5, 0.75):
            mis, ab = [], []
            for T in Ts:
                make = lambda T=T: WeightedHistory(Intervals, T, min(0.25, T ** (alpha - 1)))
                m, a, n_clean = stats(target, make, NoInjection(), T, runs)
                rows.append(row("scaling", f"{tname}, alpha={alpha}", "Alg. 2 (BEGNY26)", T, m, a, n_clean))
                mis.append(m[0])
                ab.append(a[0])
            # Exponent fits; a series that stays at 0 has no meaningful slope.
            fit = lambda v: np.polyfit(np.log(Ts), np.log(v), 1)[0] if min(v) > 0 else float("nan")
            rows.append(["scaling-fit", f"{tname}, alpha={alpha}", "exponents (mis, abs) vs theory (<=a, <=1-a)",
                         "", fit(mis), "", "", fit(ab), "", "", f"{alpha} / {1 - alpha}"])
            ax.plot(Ts, ab, "o-", label=f"alpha={alpha}: abs slope {fit(ab):.2f} (<= {1 - alpha:.2f})")
        ax.set(xscale="log", yscale="log", xlabel="T", ylabel="clean abstentions", title=f"Alg. 2, {tname}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "scaling.png", dpi=150)
    return rows


def runtime(runs):
    rows = []
    for T in (250, 500, 1000, 2000):
        for name, make in (("Alg. 2", lambda: WeightedHistory(Intervals, T, 0.1)),
                           ("Replay-safe", lambda: ReplaySafe(Intervals, T, 0.1)),
                           ("AbstainBoost, windows", lambda: AbstainBoost(Intervals, T, window_family(40, 20)))):
            start = time.perf_counter()
            for seed in range(3):
                run(NARROW, make(), NoInjection(), T, seed)
            secs = (time.perf_counter() - start) / 3
            rows.append(["runtime", "none", name, T, secs, "", "", "", "", "", "seconds per run"])
    return rows


STUDIES = {"attack": attack, "table": table, "boost": boost, "scaling": scaling, "runtime": runtime}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--only", choices=list(STUDIES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, study in STUDIES.items():
        if args.only in (None, name):
            new = study(args.runs)
            rows += new
            for r in new:
                print(*(f"{v:.2f}" if isinstance(v, float) else v for v in r), sep=" | ")
    with open(OUT / "findings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "setting", "learner", "T", "mis_mean", "mis_sd", "mis_mcse",
                    "abs_mean", "abs_sd", "abs_mcse", "n_clean_or_note"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
