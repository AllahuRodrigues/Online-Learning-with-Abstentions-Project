# Online Learning with Abstentions

Code for our S&DS 6690 final project at Yale (Fall 2026), by Alláh-u-Abhá Rodrigues, Dasha Dziadzinets and Joselyn Galicia.

## The problem

A learner sees a stream of points and labels each one 0 or 1, or says "I don't know" (abstains). Most points are clean draws from some distribution μ. An adversary can slip in points of its own whenever it wants, and the learner can't tell which is which. Labels are always correct.

The learner pays for two things:
- **mistakes:** a wrong label, on any point;
- **clean abstentions:** an "I don't know" on a clean point.

Abstaining on the adversary's points is free. That's what keeps the problem learnable: without it, an adversary can force a mistake every round, even for simple thresholds.

## What we found

Full statements and proofs are in [docs/results.md](docs/results.md). Dasha is checking each step.

**1. An adaptive adversary breaks the newest algorithm.**
- Blanchard, Edelman, Goel, Narayanan and Yu (arXiv 2611.28579, Nov 2026) prove that their Algorithm 2 abstains rarely, but only against adversaries that plan everything in advance.
- Our adversary watches the stream and copies every clean point right after it arrives.
- After that, Algorithm 2 behaves exactly like the naive learner that abstains whenever it isn't sure. On intervals where every label is 0, it abstains on every single clean point: 1,000 out of 1,000 at T = 2000, in all 30 runs.
- The reason: a repeated point can't be flipped alone, so it stops counting toward the algorithm's uncertainty score. The score sits at 1, and both labels look equally good.

**2. A small fix keeps every guarantee and stops the attack.**
- ReplaySafe remembers the label of every input it has seen, and only sends new inputs to Algorithm 2.
- We prove three things about it:
  - it keeps Algorithm 2's mistake bound against any adversary;
  - it gets the same abstention bound as the no-attack case against any adversary that only replays old points;
  - it loses nothing against the adversaries the paper covers.
- In the experiments it goes from 1,000 clean abstentions back to 6.8.

**3. AbstainBoost is very far from practical.**
- With the parameters in Yu and Blanchard's proof, the guarantee says nothing below about T = 10¹⁰. Past that point it needs on the order of 10^(millions) weak learners.
- We ran it with small families of weak learners instead. At T = 1000 it abstained on 43 to 247 clean points, against 1.9 for Algorithm 2. That held even when we told it which rounds were clean (51).
- It is also about 16 times slower.

**4. The measured rates sit under the theory.** On a narrow interval, Algorithm 2's clean abstentions grow like T^0.60, T^0.43 and T^0.11 for the three settings we tried. The bounds are T^0.75, T^0.5 and T^0.25.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                     # 79 tests (32 + 47 in tests/audit)
python scripts/clean_rates.py           # clean-abstention rates for the report's Table 2
python experiments.py --T 1000 --runs 20
python findings.py --runs 30            # about 12 minutes
```

Results go to `results/` and `results/findings/`.

## What's in here

| File | What it does |
|---|---|
| `abstention/classes.py` | Thresholds and intervals on [0, 1], with exact formulas for ρ_k and for which past points are still ambiguous |
| `abstention/learners.py` | Disagreement learner and ERM baselines; Goel et al.'s Algorithms 1 and 2; Algorithms 1 and 2 from the Nov 2026 paper; ReplaySafe |
| `abstention/abstainboost.py` | AbstainBoost: weak learners plus the multi-layer boosting step |
| `abstention/adversaries.py` | Six adversaries, including Shadow (the attack) and Uncertain |
| `tests/` | Fast formulas against brute force, and every bound the papers say holds on every run |
| `tests/audit/` | Exact finite-domain checks of the report's lemmas and counterexamples, and the assumption-violation runs |
| `scripts/clean_rates.py` | Per-run clean-abstention rates reported in the final report |

## Things we changed on purpose

- **Goel et al.'s Algorithm 1** drops levels in a loop, not once per round. It also uses the ρ₁ rule before falling back to the disagreement learner. Their proof needs both.
- **AbstainBoost's weak learners** abstain on their own sample rounds instead of guessing labels there. With full feedback, those guesses are only used on those rounds.
- **AbstainBoost's constants** (group sizes, ε, M, s_max) are ours. The paper's make the guarantee empty at any size we can run.
- **ERM** uses the forced label whenever one exists. Without that, floating-point rounding made it contradict its own data.

## Limits

- We only ran thresholds and intervals, with μ uniform on [0, 1], and T up to 2000.
- ReplaySafe's guarantees need μ to have no atoms. The proofs doc has a fallback for when it does.
- We have no guarantee against general adaptive adversaries. That is still open, as the Nov 2026 paper says.
- The "infinite Littlestone dimension" attack on thresholds stops working after about 50 rounds in 64-bit floats, because it needs exact real numbers.
