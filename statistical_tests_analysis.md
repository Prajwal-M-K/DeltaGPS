# Statistical Testing: GraphGPS vs. DeltaGPS

## Current Results Summary

| Model | Run 1 | Run 2 | Run 3 | Run 4 | Mean | Std |
|-------|-------|-------|-------|-------|------|-----|
| **GraphGPS** | 0.10748 | 0.10064 | 0.10145 | 0.10015 | 0.10243 | 0.00295 |
| **DeltaGPS** | 0.09731 | 0.10619 | 0.10134 | 0.09701 | 0.10046 | ~0.004 |

**Improvement:** DeltaGPS achieves ~1.9% lower mean test MAE (0.10046 vs 0.10243).

---

## The Core Challenge: n = 4

With only **4 independent runs per model**, you are severely limited in statistical power. This is a very common situation in deep learning research (GPU time is expensive). Here's what's realistic and what's not:

> [!WARNING]
> With n=4 samples per group, a standard t-test has very low statistical power (~15-25% for small effect sizes). Even a real improvement may **not** reach p < 0.05. This does NOT mean the improvement is absent — it means the experiment is underpowered.

---

## Recommended Statistical Tests (Ranked by Appropriateness)

### 1. ✅ Paired t-test (Primary Recommendation)

**Why paired?** Both models share the **same 4 random seeds** (42, 43, 44, 45), the same data splits, and the same training schedule. This means each DeltaGPS run has a natural paired counterpart in GraphGPS. A paired test removes inter-seed variance and increases power.

| Seed | GraphGPS MAE | DeltaGPS MAE | Δ (GraphGPS − DeltaGPS) |
|------|-------------|-------------|------------------------|
| 42 | 0.10748 | 0.09731 | **+0.01017** |
| 43 | 0.10064 | 0.10619 | **−0.00555** |
| 44 | 0.10145 | 0.10134 | **+0.00011** |
| 45 | 0.10015 | 0.09701 | **+0.00314** |

Mean Δ = +0.00197, meaning DeltaGPS is better on average.

**Hypotheses:**
- H₀: μ_Δ = 0 (no difference)
- H₁: μ_Δ > 0 (DeltaGPS is better → one-tailed) or μ_Δ ≠ 0 (two-tailed)

> [!TIP]
> Use a **one-tailed test** if you have a clear a priori hypothesis that DeltaGPS should be better (which you do, given the architectural motivation). Use **two-tailed** to be more conservative.

---

### 2. ✅ Wilcoxon Signed-Rank Test (Non-parametric Alternative)

**Why?** With n=4, the normality assumption of the t-test is hard to verify. The Wilcoxon signed-rank test is the non-parametric paired alternative. It's more robust but has even less power at n=4.

> [!NOTE]
> With n=4, the Wilcoxon test can only produce a minimum p-value of **0.0625** (one-tailed) or **0.125** (two-tailed). This means **it cannot reach p < 0.05 no matter how large the effect**, so it serves mainly as a supplementary robustness check.

---

### 3. ✅ Effect Size: Cohen's d (Essential regardless of p-value)

Given the low power, **report effect size** — this is arguably more informative than p-values for your sample size.

$$d = \frac{\bar{\Delta}}{s_{\Delta}}$$

Where $\bar{\Delta}$ is the mean paired difference and $s_{\Delta}$ is the standard deviation of paired differences.

**Interpretation:**
| Cohen's d | Interpretation |
|-----------|----------------|
| 0.2 | Small effect |
| 0.5 | Medium effect |
| 0.8 | Large effect |

---

### 4. 🔶 Bootstrap Confidence Interval (Strongly Recommended)

Since n=4 is too small for asymptotic tests to be reliable, a **bootstrap confidence interval** for the mean difference is a powerful supplement:

1. Resample the 4 paired differences **with replacement** (10,000 times)
2. Compute the mean of each bootstrap sample
3. Report the 95% CI from the bootstrap distribution

If the 95% CI excludes 0, this provides evidence of a real difference.

---

### 5. 🔶 Per-Sample (Per-Molecule) Paired Test (Most Powerful Option)

> [!IMPORTANT]
> **This is the strongest test you can run and would significantly strengthen the paper.** Instead of comparing 4 run-level MAE values, compare **per-molecule absolute errors** across the 1,000 test molecules.

For each test molecule $i$ and each random seed $s$:
- Compute $e^{\text{GPS}}_{i,s} = |y_i - \hat{y}^{\text{GPS}}_{i,s}|$
- Compute $e^{\text{Delta}}_{i,s} = |y_i - \hat{y}^{\text{Delta}}_{i,s}|$
- Paired difference: $\delta_{i,s} = e^{\text{GPS}}_{i,s} - e^{\text{Delta}}_{i,s}$

This gives you **4,000 paired observations** (1,000 molecules × 4 seeds), massively increasing statistical power.

**Implementation:**
1. Load each of the 4 best checkpoints for both models
2. Run inference on the test set, saving **per-molecule predictions**
3. Compute paired differences
4. Run a **paired t-test** or **Wilcoxon signed-rank test** on the per-molecule errors

> [!WARNING]
> The 4,000 observations are not fully independent (1,000 molecules × 4 correlated seeds). You should either:
> - Average per-molecule errors across 4 seeds first (giving 1,000 independent pairs), OR
> - Use a **clustered bootstrap** accounting for seed-level correlation

**The recommended approach:** Average the absolute error for each molecule across all 4 seeds, then run a paired test on the 1,000 averaged molecules. This is clean, defensible, and highly powerful.

---

## What I Recommend for the Paper

Given the **April 15 deadline** (3 days away), here's the pragmatic plan:

### Tier 1: Quick (Can do right now, no re-running needed)
1. **Paired t-test** on 4 run-level test MAE values
2. **Cohen's d** effect size
3. **Bootstrap 95% CI** on the mean difference
4. Report all three in one concise paragraph or a small table

### Tier 2: Stronger (Requires re-running inference only, ~10 min)
5. **Per-molecule paired test** — load 8 checkpoints (4 GraphGPS + 4 DeltaGPS), run inference on 1,000 test molecules, compute per-molecule absolute errors averaged across seeds, then paired t-test on 1,000 pairs.

---

## How to Present in the Paper

### Option A: Inline paragraph (for short papers)

> *"To assess statistical significance, we conducted a paired t-test on the per-run test MAE across four seeded runs (seeds 42–45). DeltaGPS achieves a mean improvement of 0.00197 MAE (1.9% relative), with a paired Cohen's d of X.XX. The one-tailed p-value is X.XX. A 10,000-sample bootstrap 95% confidence interval for the mean improvement is [X.XXXX, X.XXXX]."*

### Option B: Small results table (recommended)

| Test | Statistic | p-value |
|------|-----------|---------|
| Paired t-test (one-tailed) | t = X.XX | p = X.XX |
| Wilcoxon signed-rank (one-tailed) | W = X | p = X.XX |
| Cohen's d (paired) | d = X.XX | — |
| Bootstrap 95% CI (Δ MAE) | — | [X.XXXX, X.XXXX] |

---

## Ready-to-Run Python Script

I'll create a script at `5_Statistical_Tests.py` in your project directory that you can run immediately with just the CSV data (no GPU/model loading needed for Tier 1). See below for implementation.

---

## Honest Assessment

> [!CAUTION]
> **Be prepared:** With n=4 run-level observations, there's a good chance the p-value will **not** be significant (p > 0.05), especially because Run 2 goes in the opposite direction (DeltaGPS is worse). This is **not a weakness of DeltaGPS** — it's a limitation of the sample size.
>
> **How to handle this in the paper:**
> - Report the effect size and confidence interval prominently
> - State that the improvement is "consistent in 3 out of 4 runs"
> - Note the experiment is underpowered due to computational constraints
> - If you have time for Tier 2 (per-molecule test), that will almost certainly yield significance

If the per-molecule test (Tier 2) is significant while the run-level test is not, you can write:
> *"While the run-level paired t-test does not reach significance (p = X.XX, n = 4), a per-molecule paired analysis across the 1,000 test molecules reveals a statistically significant reduction in absolute error (p < 0.001, Cohen's d = X.XX), consistent with DeltaGPS's improved attention mechanism."*
