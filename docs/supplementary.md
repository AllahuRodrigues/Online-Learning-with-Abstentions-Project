# Supplementary material for the final report

This is material cut from the six-page report so the main text could stay short. The proofs of our results are in the report itself (Appendix A) and in `results.md`. Unless a line names a different source, the numbers below are means over seeds 0–29 from `python findings.py --runs 30`, with the Monte Carlo standard error in parentheses.

## Replay attack: more settings

- **Target f\* = ∅ (intervals), β = 0.1.**
  - Under Shadow, Algorithm 2 abstains on 125, 250, 500 and 1000 clean rounds for T = 250, 500, 1000 and 2000, i.e. every clean round, with zero variance.
  - ReplaySafe makes 6.83 (0.07) clean abstentions at T = 2000 with or without the attack. That's a rate of 0.34% → 0.68%, because the attack halves the number of clean rounds.
  - Near-copies (offset 10⁻⁹) give 3.33 (0.09).
  - Plot: `results/findings/attack.png`.
- **Delayed and partial copies** (f\* = ∅, β = 0.1, T = 300, 10 runs). Produced by `tests/audit/test_C_replay_attack_and_fix.py`, which writes `results/audit/replay_variants.csv`.
  - A copy made D rounds late: D = 1 or 5 gives abstention on 100% of clean rounds; D = 25 gives 22%.
  - Copying each clean point with probability q: q = 0.75, 0.5 and 0.25 give 8.3%, 5.0% and 3.2%.
- **β = 0.03, narrow interval [0.5, 0.505], T = 1000.**
  - With no injections: 20.47 (0.49) clean abstentions, a rate of 2.05%.
  - Under Shadow: Algorithm 2 makes 142.73 (28.55%) and ReplaySafe 18.17 (0.51), or 3.63%.
- **ERM (never abstains)** makes 3.37 (0.16), 2.33 (0.16) and 10.23 (0.47) mistakes with no injections, under Shadow and under Uncertain.
- **Rate definition.** `python scripts/clean_rates.py` reproduces every rate in Table 2 and above (`results/clean_rates.csv`). Under Uncertain the number of clean rounds varies by run. The report averages Abs/n_clean per run: 11.54% for Disagreement, while the ratio of means would be 10.66%.

## AbstainBoost

**Feasibility** with Yu–Blanchard's constants (arXiv v2, App. B.2), d = 1, natural log:

| α | ε < 1 from | log₁₀ L there | 18ε < 1 from | log₁₀ L there |
|---|---|---|---|---|
| 1/4 | T ≈ 10⁹ | 1.6×10⁶ | T ≈ 10¹⁶ | 1.5×10⁸ |
| 1/3 | T ≈ 10⁶ | 3.5×10⁵ | T ≈ 10¹¹ | 4.6×10⁷ |

**Small families**, run with our own constants, so the paper's guarantees don't apply. The adversary injects near the target's endpoints on half the rounds (T = 1000, n_clean = 502.7). Clean abstentions:

| Family | Clean abstentions |
|---|---|
| 25 windows of consecutive rounds | 42.87 (0.50) |
| told the true clean rounds, plus 10 decoys (a diagnostic) | 51.10 (0.39) |
| 25 random 40-round subsets | 246.67 (2.33) |
| Algorithm 2 | 1.90 (0.25) |
| plain disagreement learner | 1.90 |

The disagreement learner matching Algorithm 2 means this adversary is easy. Runtime at T = 2000: 9.1 s per run against 0.57 s for Algorithm 2.

**Exact minimum families** (integer programming, `tests/audit/test_D_abstainboost_counting.py`), the smallest family of n-subsets that always keeps an all-clean member when ⌈t₀/2⌉ rounds are corrupted:

| (t₀, n) | Minimum family | 2ⁿ |
|---|---|---|
| (6, 1) | 4 | 2 |
| (6, 2) | 6 | 4 |
| (8, 1) | 5 | 2 |
| (8, 2) | 7 | 4 |
| (8, 3) | 20 | 8 |
| (10, 2) | 8 | 4 |
| (10, 3) | 20 | 8 |

## Growth rates of Algorithm 2

Narrow interval, no injections, β = min(1/4, T^{α−1}), slopes fitted over T ∈ {250, 500, 1000, 2000}:

| α | Clean-abstention slope | Bound | Mistake slope |
|---|---|---|---|
| 0.25 | 0.60 | T^0.75 | −0.17 |
| 0.5 | 0.43 | T^0.5 | 0.10 |
| 0.75 | 0.11 | T^0.25 | 0.44 |

Four horizons in one decade are too few to estimate exponents, so read these as descriptive only.

## Proof sketches of cited results

- **Known μ with one potential** (Blanchard et al., Thm 3.1). While f\* ∈ V, 1 ≤ Θ_β ≤ (1+β)^d, and each mistake multiplies Θ_β by at most 3/4. Weight Lemma 1's inequality by β^k and add over k. The mean of the extension term is at most Θ_β/β, so Markov gives P(abstain | clean) ≤ 2/β per round.
- **Plain history potential** (Blanchard et al., Sec. 4.3). At most 2d(1+2β)(1+β)/β positions are "bad". With the injected points first and the clean points in random order, the i-th clean point is bad with probability at most that number over i. Summed, this gives O((d/β) log T).
- **Lower bound** (Blanchard et al., Thm 4.2, d = 1).
  - The class is paths in a b-ary tree, and the first appearance of each child is risky (error ≥ 1/b).
  - There are L rows, and one hidden row is the clean one, so E[Abs] = E[N⊥]/L.
  - Ω(b) risky appearances per row, together with E[Abs] ≤ A, gives E[Mis] ≳ T/A for b ≍ A.

## Worked example (fuller version)

- **Thresholds.** ρ₁ = gap length and ρ₂ = 0. The level-1 rule never abstains, because the two branches split the gap.
- **Intervals, Goel et al. by hand** (T = 100, f\* = [0.25, 0.35]):
  - Round 1, x = 0.3: branches 0.58 and 0.42, so it predicts 0, which is a mistake, and ρ₂ goes from 1 to 0.42.
  - Round 2, x = 0.9: branches 0.36 and 0.06, so it predicts 0, correctly.
  - Round 3, x = 0.31: branches 0.006 and 0.354, so it predicts 1, correctly.
  - Later, with g_L = 0.001 and g_R = 0.5, the learner abstains only on the thin left gap.

## Numbering

`results.md` → report: Fact 0 and Lemma 1 → Lemma 3; Theorem 1 → Theorem 4; Proposition 2 → Proposition 5; Theorem 3 → Theorem 6; Theorem 4 → Theorem 8.
