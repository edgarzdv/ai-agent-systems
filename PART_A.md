# Part A — mathematics and statistics

## A1. Reliability of a multi-step agent

1. All `k` independent calls must succeed, so `P(task succeeds) = p^k`.

2. A step fails only when all `r + 1` independent attempts fail. Its success probability is `q = 1 - (1-p)^(r+1)`, hence `P(task succeeds) = q^k`.

3. We require `[1 - 0.1^(r+1)]^8 >= 0.99`. For `r=1`, this is `0.99^8 = 0.9227447`; for `r=2`, it is `0.999^8 = 0.9920279`. Thus the smallest integer is **two retries** (three attempts per step).

4. Let `N` be attempts at a reached step, capped at `r+1`. By the tail-sum formula, `E[N] = sum_(i=0)^r (1-p)^i = [1-(1-p)^(r+1)]/p = q/p`. If the task stops when a step exhausts its retries, step `j+1` is reached with probability `q^j`. Therefore `E[total calls] = (q/p) sum_(j=0)^(k-1) q^j = (q/p)(1-q^k)/(1-q)` for `q != 1`; at `q=1` it is `kq/p`. With `k=8, p=0.9, r=2`, this is `1.11 × 7.97205593 = 8.84898208` calls. If an implementation always attempts all eight steps even after failure, its expectation would instead be `8 × 1.11 = 8.88`; that is a different stopping rule.

5. Independence with a fixed `p` is especially unrealistic: outages and bad arguments can make consecutive attempts fail together. Correlation would reduce the gain from retries, so the `99.2%` figure is optimistic.

## A2. Comparing two agent versions

1. A passes `39+2=41` of 50, or **82%**. B passes `39+7=46` of 50, or **92%**.

2. Use an **exact, one-sided McNemar test**, equivalently a binomial test on discordant pairs. The 50 scenarios are shared; their outcomes are paired, whereas a standard two-proportion z-test assumes independent samples and discards that pairing.

3. Under equal performance, among the `2+7=9` discordant scenarios, B-only wins follow `X ~ Binomial(9, 1/2)`. The one-sided p-value is `P(X >= 7) = [C(9,7)+C(9,8)+C(9,9)]/2^9 = (36+9+1)/512 = 0.08984375`. At 5%, **do not reject equal performance**. B's observed improvement is suggestive but not established by this sample.

4. Freeze both versions, scenario definitions, grading rules and the one-sided hypothesis before the next round. Collect more independently sampled, representative scenarios; run both versions on every scenario in randomized order with the same conditions, and record discordant pairs. Plan sample size around the discordance rate and the minimum improvement worth detecting, then report a paired effect interval and the exact test; repeated model samples on one scenario should be grouped rather than treated as independent new scenarios.

## A3. How many scenarios?

Using the normal (Wald) planning approximation, the half-width is `h ≈ z_(0.975) sqrt[p(1-p)/n]`. Solving for `n`, `n >= z²p(1-p)/h² = 1.96² × 0.85 × 0.15 / 0.03² = 544.2267`, so **545 independent scenarios**. This is a planning estimate, not a guarantee of realized width or coverage. The Wald interval can under-cover at small `n` or rates near 0 or 1; Wilson or exact intervals are better for reporting, and correlated scenarios reduce effective sample size.

## A4. Correcting an LLM judge

Let `t` be the true pass rate, `o` the judge-positive rate, `Se` sensitivity and `Sp` specificity. By total probability, `o = Se·t + (1-Sp)(1-t) = (Se+Sp-1)t + 1-Sp`. Thus `t = (o+Sp-1)/(Se+Sp-1)`, provided `Se+Sp>1`. Here `t = (0.75+0.80-1)/(0.90+0.80-1) = 0.55/0.70 = 0.785714`, about **78.6%**.

One practical problem is distribution shift: sensitivity and specificity estimated on earlier answers may differ on the new batch, biasing the corrected estimate. Sampling uncertainty in all three inputs must also be propagated; a plug-in estimate alone hides it.

## A5. Learned escalation classifier

1. A classifier that always predicts “no escalation” already gets `95%` accuracy when prevalence is `5%`. Report an escalation confusion matrix, **recall/sensitivity**, **precision**, false-negative rate, PR-AUC, calibration and expected cost at an operational threshold; include confidence intervals and subgroup checks where useful.

2. `99%` training versus `81%` validation accuracy most likely indicates **overfitting** (also check for a distribution or preprocessing mismatch). Two concrete remedies are stronger regularization with simpler features, and more representative labeled training data with a clean split that prevents customer or request leakage.

3. Let `s=P(escalation needed | request)`. Escalating has expected false-positive cost `1·(1-s)`; not escalating has expected false-negative cost `20s`. Escalate when `1-s < 20s`, or **`s > 1/21 ≈ 0.04762`**. At equality either action has the same expected cost. This assumes no other costs or constraints.

4. Calibration means that among cases assigned probability `s` (or a narrow bin around it), approximately fraction `s` truly need escalation. Check a held-out reliability diagram and Brier score or log loss, preferably with intervals in the low-probability region near `1/21`; calibrate on separate data if needed. The cost comparison uses `s` as a real event probability, so an uncalibrated score makes the derived threshold invalid.
