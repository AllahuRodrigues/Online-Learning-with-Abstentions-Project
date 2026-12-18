"""Clean-abstention rates for Table 2 of the final report.

    python scripts/clean_rates.py

Runs the narrow-interval table (T = 1000, seeds 0-29) and the all-zero attack
(T = 2000) and prints, per learner, the clean abstentions and the rate
Abs / n_clean averaged over runs, each with its Monte Carlo standard error.
Writes results/clean_rates.csv. Takes about 3 minutes.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention.adversaries import NoInjection, Shadow, Uncertain  # noqa: E402
from abstention.classes import Intervals  # noqa: E402
from abstention.learners import Disagreement, ReplaySafe, WeightedHistory  # noqa: E402
from abstention.simulate import run, summarize  # noqa: E402

NARROW, EMPTY, SEEDS = Intervals(0.5, 0.505), Intervals(1.0, 0.0), range(30)


def stats(target, make, adv, T):
    runs = [run(target, make(), adv, T, s) for s in SEEDS]
    ab = summarize([r["clean_abstentions"][-1] for r in runs])
    rate = summarize([r["clean_abstentions"][-1] / r["n_clean"] for r in runs])
    return ab, rate


def main():
    T, rows = 1000, []
    learners = {
        "Disagreement": lambda: Disagreement(Intervals, T),
        "Alg. 2, beta=0.18": lambda: WeightedHistory(Intervals, T, 0.18),
        "ReplaySafe, beta=0.18": lambda: ReplaySafe(Intervals, T, 0.18),
        "Alg. 2, beta=0.03": lambda: WeightedHistory(Intervals, T, 0.03),
        "ReplaySafe, beta=0.03": lambda: ReplaySafe(Intervals, T, 0.03),
    }
    for adv in (NoInjection(), Shadow(), Uncertain(Intervals, 0.5)):
        for name, make in learners.items():
            rows.append(["narrow, T=1000", adv.name, name, *stats(NARROW, make, adv, T)])
    for adv in (NoInjection(), Shadow()):
        rows.append(["empty, T=2000", adv.name, "ReplaySafe, beta=0.1",
                     *stats(EMPTY, lambda: ReplaySafe(Intervals, 2000, 0.1), adv, 2000)])
    out = ROOT / "results" / "clean_rates.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "adversary", "learner", "abs_mean", "abs_mcse", "rate_mean", "rate_mcse"])
        for setting, adv, name, ab, rate in rows:
            w.writerow([setting, adv, name, ab[0], ab[2], rate[0], rate[2]])
            print(f"{setting} | {adv} | {name} | abs {ab[0]:.2f} ({ab[2]:.2f}) | "
                  f"rate {100 * rate[0]:.2f}% ({100 * rate[2]:.2f})")


if __name__ == "__main__":
    main()
