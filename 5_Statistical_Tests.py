# -*- coding: utf-8 -*-
"""
Statistical Significance Tests: GraphGPS vs. DeltaGPS
=====================================================
Tier 1 tests (run-level, no GPU needed):
  1. Paired t-test
  2. Wilcoxon signed-rank test
  3. Cohen's d effect size
  4. Bootstrap confidence interval

Run:  python 5_Statistical_Tests.py
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
from scipy import stats

# -- Raw test MAE from 4 seeded runs (seeds 42-45) ---------------------
graphgps_test_mae = np.array([0.10063953, 0.10747717 , 0.10145437, 0.10015348])
deltagps_test_mae = np.array([0.09730756, 0.10618638, 0.10134003, 0.09701000])

# -- Paired differences (positive = DeltaGPS is better) ----------------
diffs = graphgps_test_mae - deltagps_test_mae

print("=" * 60)
print("  STATISTICAL TESTS:  GraphGPS  vs.  DeltaGPS")
print("=" * 60)
print()

# -- 0. Descriptive Statistics -----------------------------------------
print("--- Descriptive Statistics ---")
print(f"  GraphGPS  :  {graphgps_test_mae.mean():.6f} +/- {graphgps_test_mae.std(ddof=1):.6f}")
print(f"  DeltaGPS  :  {deltagps_test_mae.mean():.6f} +/- {deltagps_test_mae.std(ddof=1):.6f}")
print(f"  Delta (GPS-Delta): {diffs}")
print(f"  Mean Delta    :  {diffs.mean():.6f}  ({diffs.mean()/graphgps_test_mae.mean()*100:.2f}% relative)")
print(f"  Std  Delta    :  {diffs.std(ddof=1):.6f}")
print(f"  Runs where DeltaGPS wins: {(diffs > 0).sum()}/4")
print()

# -- 1. Paired t-test --------------------------------------------------
print("--- 1. Paired t-test ---")
t_stat, p_two = stats.ttest_rel(graphgps_test_mae, deltagps_test_mae)
p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
print(f"  t-statistic :  {t_stat:.4f}")
print(f"  p (two-tailed):  {p_two:.4f}")
print(f"  p (one-tailed):  {p_one:.4f}  (H1: DeltaGPS < GraphGPS)")
if p_one < 0.05:
    print("  -> Significant at alpha=0.05 (one-tailed) [YES]")
elif p_one < 0.10:
    print("  -> Marginally significant at alpha=0.10 (one-tailed)")
else:
    print("  -> Not significant at alpha=0.10 (expected with n=4)")
print()

# -- 2. Wilcoxon signed-rank test --------------------------------------
print("--- 2. Wilcoxon Signed-Rank Test ---")
try:
    w_stat, p_wilcox_two = stats.wilcoxon(diffs, alternative='two-sided')
    _, p_wilcox_one = stats.wilcoxon(diffs, alternative='greater')
    print(f"  W-statistic :  {w_stat:.4f}")
    print(f"  p (two-tailed):  {p_wilcox_two:.4f}")
    print(f"  p (one-tailed):  {p_wilcox_one:.4f}")
except ValueError as e:
    p_wilcox_one = None
    w_stat = None
    print(f"  Could not compute: {e}")
print("  Note: Min possible one-tailed p with n=4 is 0.0625")
print()

# -- 3. Cohen's d (paired) --------------------------------------------
print("--- 3. Effect Size: Cohen's d (paired) ---")
cohens_d = diffs.mean() / diffs.std(ddof=1)
print(f"  Cohen's d  :  {cohens_d:.4f}")
if abs(cohens_d) >= 0.8:
    print(f"  Interpretation: Large effect")
elif abs(cohens_d) >= 0.5:
    print(f"  Interpretation: Medium effect")
elif abs(cohens_d) >= 0.2:
    print(f"  Interpretation: Small effect")
else:
    print(f"  Interpretation: Negligible effect")
print()

# -- 4. Bootstrap 95% Confidence Interval -----------------------------
print("--- 4. Bootstrap 95% CI for Mean Delta ---")
rng = np.random.default_rng(seed=42)
n_boot = 10_000
boot_means = np.array([
    rng.choice(diffs, size=len(diffs), replace=True).mean()
    for _ in range(n_boot)
])
ci_lower = np.percentile(boot_means, 2.5)
ci_upper = np.percentile(boot_means, 97.5)
print(f"  Bootstrap mean Delta :  {boot_means.mean():.6f}")
print(f"  95% CI               :  [{ci_lower:.6f}, {ci_upper:.6f}]")
if ci_lower > 0:
    print("  -> CI excludes 0: evidence of real improvement [YES]")
else:
    print("  -> CI includes 0: cannot exclude null hypothesis")
print()

# -- 5. Summary Table (copy-paste into paper) --------------------------
print("--- Summary Table (for paper) ---")
print()
print("| Test | Statistic | p-value |")
print("|------|-----------|---------|")
print(f"| Paired t-test (one-tailed) | t = {t_stat:.3f} | p = {p_one:.4f} |")
if w_stat is not None:
    print(f"| Wilcoxon signed-rank (one-tailed) | W = {w_stat:.0f} | p = {p_wilcox_one:.4f} |")
print(f"| Cohen's d (paired) | d = {cohens_d:.3f} | -- |")
print(f"| Bootstrap 95% CI (Delta MAE) | -- | [{ci_lower:.5f}, {ci_upper:.5f}] |")
print()
print("=" * 60)

# -- 6. Recommendation ------------------------------------------------
print()
print("--- Recommendation ---")
print()
print("For your paper, report all four metrics in a small table or")
print("paragraph. Emphasize Cohen's d and the bootstrap CI, as these")
print("are more informative than p-values at n=4.")
print()
print("For a MUCH stronger result: run per-molecule paired tests")
print("(Tier 2). This requires loading checkpoints and running")
print("inference on the test set to get per-molecule predictions.")
