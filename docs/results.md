# What we found about Algorithm 2 (draft, Dasha please check every step)

Everything here is about Algorithm 2 from Blanchard, Edelman, Goel, Narayanan and Yu, *Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections* (arXiv 2611.28579, posted Nov 21, 2026). I'll call it BEGNY26. Section and theorem numbers are from their v1.

The short version: Algorithm 2 is only proved to work against oblivious adversaries. We show an adaptive adversary that makes it abstain on every clean point. Then we give a small change, ReplaySafe, that keeps every guarantee Algorithm 2 has and also survives that adversary.

## The setup we use

**Protocol.** Each round:
1. The adversary decides whether to inject (c_t = 1) or not (c_t = 0). It decides before any fresh draw.
2. If c_t = 0, the point x_t is drawn from μ. If c_t = 1, the adversary picks x_t.
3. The learner sees x_t and predicts 0, predicts 1, or abstains (⊥).
4. The learner sees the true label y_t = f\*(x_t), every round.

There are two errors:
- **Mistakes:** wrong predictions, on any round.
- **Clean abstentions:** abstentions on rounds with c_t = 0. Abstaining on an injected point costs nothing.

**Shattered sets of a history** (their Sec. 4.1). Take a labeled history S = (x_1, y_1), …, (x_n, y_n). A set of positions U is shattered in S if:
- you keep every label outside U fixed, and
- for every way of relabeling the points in U, some f in F still fits all the data.

The empty set always counts when S is realizable.

**Algorithm 2.**
- Each point u gets a weight λ_u = β(1 + (t − u)β/d). Older points weigh more.
- The potential Θ(S) adds up, over every shattered set U, the product of the weights in U. It is 0 if S isn't realizable.
- When x_t arrives, it computes P_0 = Θ(S with (x_t, 0) added) and P_1 = Θ(S with (x_t, 1) added).
- If both are bigger than ¾ Θ(S), it abstains. Otherwise it predicts the label with the bigger potential.
- Then it adds (x_t, y_t) to the history.

One reading choice: we evaluate the weights in Θ(S_{t−1}) at time t − 1. Nothing below depends on it.

## Fact 0: a repeated point is never shattered

Say x_j = x_k for two different positions j and k. Clean labels make their labels equal. Then no shattered set contains j.
- **If k is outside U,** its label is fixed. Flipping x_j alone would mean one function gives the same input two labels.
- **If k is inside U,** pick different labels for j and k. Same problem.

## Lemma 1: what Algorithm 2 does when every past point is repeated

**Claim.** Suppose every point in the history S_{t−1} shows up at least twice, and let V be the classifiers that fit S_{t−1}. Then:
- if x_t is in the disagreement region of V (both labels still possible), Algorithm 2 abstains;
- otherwise it predicts the forced label, which is right.

**Why.**
1. By Fact 0, the only shattered set is the empty set, so Θ(S_{t−1}) = 1.
2. If both labels are possible, both new histories are realizable. So P_0 and P_1 are each at least 1, because the empty set alone gives 1.
3. Then min(P_0, P_1) ≥ 1 > ¾. That's the abstain rule.
4. If only one label is possible, the other potential is 0. The algorithm predicts the possible one.

## Theorem 1: an adaptive attack that turns Algorithm 2 into the disagreement learner

**The Shadow adversary.** Right after every clean round, inject an exact copy of the point that just came in. It's adaptive because it has to see the clean draws.

**Claim.** Say μ has no atoms. Against Shadow, on every clean round, Algorithm 2 does exactly what the plain disagreement learner does: it abstains if and only if the point is still ambiguous. Also:
- it makes no mistakes on clean rounds;
- injected rounds cost nothing, because their labels are already known.

**Why.** Clean rounds alternate with their copies. So when a clean point arrives, every earlier point has shown up exactly twice, and Lemma 1 applies. On an injected round, the point was just labeled, so its label is forced.

**Corollary.** Take F = intervals on [0, 1], including the empty interval, f\* = the empty interval (every label is 0), and μ continuous, for example uniform. Then for every β > 0, Algorithm 2 abstains on all ⌈T/2⌉ clean rounds, with probability 1.

**Why.** Every label is 0, so the only points with a known label are the ones already seen. A fresh clean point is ambiguous with probability 1.

**How this compares to the paper.**
- With no injections, their Theorem 4.1 gives about (d/β) log(1 + βT/d) clean abstentions, which grows much slower than T.
- So the "oblivious" condition in their theorem can't just be dropped.
- This does not contradict them. For adaptive adversaries they use a different algorithm (Sec. 6, which needs finite reduction dimension).
- They also already point out, in Sec. 4.1, that duplicates break *normalized* leave-out counts. Our point is that duplicates break the *unnormalized* potential too, for a different reason: they pin labels, so they remove shattered sets.

Checked in code: `tests/test_learners.py::test_theorem1_*`, an exact match for several values of β.

## The fix: ReplaySafe

**The algorithm.** Keep a dictionary of every input seen so far, with its label.
- If x_t is already in the dictionary, predict its stored label. That's always right, since labels are clean.
- If x_t is new, ask Algorithm 2. Algorithm 2 only ever sees first occurrences, and it counts ages along that shorter sequence.

### Proposition 2: same mistake bound, against any adversary

**Claim.** For every adversary, adaptive or not, on every run, and for every β in (0, 1/4]:

> mistakes ≤ 2β / (log(4/3) + 2β) · N_T ≤ 2β / (log(4/3) + 2β) · T,

where N_T is the number of distinct inputs.

**Why.**
1. Repeats never cause mistakes.
2. Algorithm 2 runs on the first occurrences, which form a realizable sequence of length N_T.
3. Their Theorem 4.1 (eq. 2) holds "on every realizable labeled interaction". We checked that wording in the PDF.
4. Algorithm 2 never uses the horizon T, so the bound applies with N_T in place of T.

### Theorem 3: replay attacks no longer work

**Replay adversary.** An adaptive adversary whose injections are always copies of points already seen.

**Claim.** Say μ has no atoms and β is in (0, 1/4]. Against any replay adversary, ReplaySafe's expected clean abstentions are at most those of Algorithm 2 on T clean draws with no injections at all. Their Theorem 4.1 (eq. 3) bounds that by about (d/β) log(1 + βT/d). The mistake bound from Proposition 2 still holds.

**Why.**
1. A clean draw is independent of the finite history, so with probability 1 it's a new point.
2. Every injection is a copy, so it never reaches Algorithm 2. That means Algorithm 2 sees exactly the clean draws, in order: Z_1, …, Z_N, with N ≤ T.
3. Keep drawing fresh points after the run ends to get an infinite sequence Z_1, Z_2, …. This sequence is i.i.d. from μ: each clean draw is independent of everything before it, including the adversary's choice to let it through.
4. Algorithm 2 is deterministic, and its step-k decision only depends on Z_1 through Z_k. So ReplaySafe's clean-round decisions are exactly Algorithm 2's decisions on Z.
5. That means ReplaySafe's clean abstentions are Algorithm 2's abstentions in the first N steps on Z.
6. Those are at most its abstentions in the first T steps on Z, which is the no-injection case covered by Theorem 4.1.

Checked in code: `test_replay_safe_sees_exactly_the_clean_stream`. With the same seed, ReplaySafe under Shadow and Algorithm 2 with no injections give the exact same clean abstentions and mistakes.

### Theorem 4: nothing lost against oblivious adversaries

**Claim.** Say μ has no atoms. Against any oblivious adversary, ReplaySafe gets the same bounds as Algorithm 2 in Theorem 4.1, with N_T ≤ T in place of T.

**Why.**
1. An oblivious adversary fixes its injection times and points in advance. It may randomize, as long as that is independent of everything else; their expectation covers "any randomization of the adversary", which we checked.
2. With probability 1, no clean draw equals an earlier point. So every clean round reaches Algorithm 2.
3. An injected point gets dropped only if it copies an earlier *injected* point. That depends only on the adversary's plan, not on the clean draws.
4. Dropping those rounds leaves another oblivious instance, with N_T ≤ T rounds and the same clean rounds. ReplaySafe runs Algorithm 2 on exactly that instance.
5. The bound in Theorem 4.1 grows with T, so N_T ≤ T only helps.

### If μ has atoms

Clean draws can then repeat, so the first occurrences are no longer an i.i.d. sample, and Theorems 3 and 4 don't apply as written. A fallback that works for any μ:
- run Algorithm 2 and ReplaySafe side by side, each on its own full history;
- predict if either one predicts.

Each mistake belongs to whichever learner spoke, so mistakes ≤ M₁ + M₂. It abstains only when both do, so clean abstentions ≤ min(A₁, A₂).

## What we are not claiming

- That ReplaySafe handles every adaptive adversary. Our `Uncertain` adversary injects fresh ambiguous points, so Theorem 3 doesn't cover it. Those results are experimental only.
- Anything about the censored model, or about their Sec. 6 algorithm.
- Better rates than BEGNY26 in their own setting. Their oblivious rates match their lower bound (Theorem 4.2) up to constants, so nothing can beat them there.

## Still to check by hand

- Fact 0 and Lemma 1 against the exact text of their Sec. 4.1.
- Step 3 of Theorem 3: the claim that the extended sequence of clean draws is i.i.d.
