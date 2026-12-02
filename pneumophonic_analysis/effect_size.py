"""
Effect Size Utilities (M2 — Stratified L3 add-on)
==================================================

Standardized effect-size estimators for paired-difference comparisons,
designed for the L3 FRC-crossing analysis but applicable to any paired
setting (above vs. below FRC, baseline vs. task, etc.).

Motivation
----------
The L3 analysis currently reports Wilcoxon signed-rank p-values, which
quantify the population-level reliability of the shift sign but not its
size relative to its own dispersion. With N = 64 segments, a p < 10^-8
result can correspond to a per-segment effect that is small relative to
the standard deviation of the shifts. To address this, we report:

  * Cohen's d (paired)         = mean(diff) / sd(diff)
  * Hedges' g                  = small-sample-corrected Cohen's d
  * Robust d                   = median(diff) / MAD(diff)   (matches our
                                 Wilcoxon non-parametric paradigm)
  * Wilcoxon r                 = |Z| / sqrt(N)              (non-parametric
                                 effect-size analogue)
  * Bootstrap 95% CIs for the median and Cohen's d
  * Sign-consistency ratio     = fraction of segments whose shift sign
                                 matches the median's sign

Companion to: scripts/analyze_l3_stratified.py
"""

from dataclasses import dataclass, asdict
from typing import Callable, Optional, Tuple
import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------

@dataclass
class PairedEffectSize:
    """
    Full set of effect-size statistics for a paired-difference distribution.

    Convention: diffs = below - above. Positive median = feature increases
    going from above-FRC to below-FRC.
    """
    n: int
    mean_diff: float
    median_diff: float
    sd_diff: float
    mad_diff: float
    cohen_d: float
    hedges_g: float
    robust_d: float
    wilcoxon_p: float
    wilcoxon_r: float
    sign_consistency: float
    median_ci: Tuple[float, float]
    cohen_d_ci: Tuple[float, float]

    def to_dict(self) -> dict:
        d = asdict(self)
        d['median_ci_lo'], d['median_ci_hi'] = d.pop('median_ci')
        d['cohen_d_ci_lo'], d['cohen_d_ci_hi'] = d.pop('cohen_d_ci')
        return d


# ---------------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------------

def median_absolute_deviation(x: np.ndarray, scale: float = 1.4826) -> float:
    """
    Median Absolute Deviation, scaled by 1.4826 to be a consistent
    estimator of sigma for normal data.
    """
    x = np.asarray(x, dtype=float)
    return float(scale * np.median(np.abs(x - np.median(x))))


def _bootstrap_ci(
    x: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """
    Percentile bootstrap confidence interval for an arbitrary statistic.
    """
    rng = rng if rng is not None else np.random.default_rng(seed=0)
    n = len(x)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = statistic(x[idx])
    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return float('nan'), float('nan')
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def compute_paired_effect_size(
    above: np.ndarray,
    below: np.ndarray,
    n_boot: int = 5000,
    rng: Optional[np.random.Generator] = None,
) -> PairedEffectSize:
    """
    Compute the full paired effect-size summary for one feature.

    Args:
        above:   per-segment feature value measured above FRC, length N
        below:   per-segment feature value measured below FRC, length N
        n_boot:  bootstrap replicates for confidence intervals
        rng:     numpy Generator for reproducibility

    Returns:
        PairedEffectSize with all summary statistics. NaN-handling: any
        pair containing NaN in either side is dropped before computation.
    """
    above = np.asarray(above, dtype=float)
    below = np.asarray(below, dtype=float)
    if above.shape != below.shape:
        raise ValueError(f"Shape mismatch: above {above.shape} vs below {below.shape}")

    diffs = below - above
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)
    if n < 3:
        raise ValueError(f"Need at least 3 paired observations, got {n}")

    mean_d = float(np.mean(diffs))
    median_d = float(np.median(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    mad_d = median_absolute_deviation(diffs)

    # Parametric effect sizes
    cohen_d = (mean_d / sd_d) if sd_d > 0 else float('nan')
    correction = 1.0 - 3.0 / (4 * n - 5) if n > 1 else 1.0   # Hedges correction
    hedges_g = cohen_d * correction
    # Non-parametric effect size (matches Wilcoxon framing)
    robust_d = (median_d / mad_d) if mad_d > 0 else float('nan')

    # Wilcoxon signed-rank (already used in current L3) + r effect size
    try:
        _, w_p = stats.wilcoxon(diffs, zero_method='wilcox', alternative='two-sided')
        if w_p > 0 and w_p < 1:
            # Convert two-sided p back to |Z| via inverse normal — large-N approx.
            z_abs = float(stats.norm.isf(w_p / 2))
            wilcoxon_r = z_abs / np.sqrt(n)
        else:
            wilcoxon_r = float('nan')
    except ValueError:
        # All-zero differences — Wilcoxon undefined
        w_p = float('nan')
        wilcoxon_r = float('nan')

    # Sign consistency: fraction of obs sharing sign with median
    if median_d != 0:
        sign_match = float(np.sum(np.sign(diffs) == np.sign(median_d)) / n)
    else:
        sign_match = 0.5

    # Bootstrap CIs
    rng = rng if rng is not None else np.random.default_rng(seed=0)
    median_ci = _bootstrap_ci(diffs, np.median, n_boot=n_boot, rng=rng)

    def _cohen_stat(arr: np.ndarray) -> float:
        s = np.std(arr, ddof=1)
        return (np.mean(arr) / s) if s > 0 else float('nan')

    cohen_ci = _bootstrap_ci(diffs, _cohen_stat, n_boot=n_boot, rng=rng)

    return PairedEffectSize(
        n=n,
        mean_diff=mean_d,
        median_diff=median_d,
        sd_diff=sd_d,
        mad_diff=mad_d,
        cohen_d=cohen_d,
        hedges_g=hedges_g,
        robust_d=robust_d,
        wilcoxon_p=float(w_p),
        wilcoxon_r=wilcoxon_r,
        sign_consistency=sign_match,
        median_ci=median_ci,
        cohen_d_ci=cohen_ci,
    )


def interpret_cohen_d(d: float) -> str:
    """
    Cohen's qualitative bins for |d|:
        <0.2  negligible   (the 'shift smaller than its SD' regime)
        <0.5  small
        <0.8  medium
        >=0.8 large
    """
    if d is None or np.isnan(d):
        return "n/a"
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"

# ---------------------------------------------------------------------------
# Repeated measures: several recordings per subject
# ---------------------------------------------------------------------------

def mixed_intercept_test(df, value: str, group: str = 'subject_id',
                         fixed: Optional[str] = None) -> dict:
    """
    Mean of `value` across the cohort when each subject contributes several
    recordings (e.g. the two sustained vowels a_2 and a_3, or several takes of
    a singer). A linear mixed model with a random intercept per subject,

        value ~ 1 [+ fixed]  +  (1 | subject),

    weighs subjects instead of treating every recording as independent.
    `fixed` is an optional extra fixed-effect term in patsy syntax, e.g.
    "C(task, Sum)" (sum coding keeps the intercept as the grand mean).

    Returns a dict with the mixed-model intercept (estimate, se, 95 % CI, p),
    the intra-class correlation (share of variance between subjects), and for
    comparison the naive one-sample t-test over recordings and the t-test over
    per-subject means.
    """
    import pandas as pd
    import statsmodels.formula.api as smf
    d = pd.DataFrame(df)[[c for c in {value, group, *(_fixed_columns(fixed))} if c]].dropna()
    out = {'n_recordings': int(len(d)), 'n_subjects': int(d[group].nunique())}
    naive = stats.ttest_1samp(d[value], 0.0)
    subj = d.groupby(group)[value].mean()
    per_subj = stats.ttest_1samp(subj, 0.0)
    out.update(naive_mean=float(d[value].mean()), naive_p=float(naive.pvalue),
               subject_mean=float(subj.mean()), subject_p=float(per_subj.pvalue))
    formula = f'{value} ~ 1' + (f' + {fixed}' if fixed else '')
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = smf.mixedlm(formula, d, groups=d[group]).fit(reml=True)
        b, se = float(fit.params['Intercept']), float(fit.bse['Intercept'])
        var_s = float(fit.cov_re.iloc[0, 0]) if fit.cov_re.size else 0.0
        out.update(mixed_mean=b, mixed_se=se, mixed_ci_lo=b - 1.96 * se, mixed_ci_hi=b + 1.96 * se,
                   mixed_p=float(fit.pvalues['Intercept']),
                   icc=var_s / (var_s + float(fit.scale)) if (var_s + fit.scale) > 0 else np.nan,
                   converged=bool(fit.converged))
    except Exception as e:  # noqa: BLE001
        out.update(mixed_mean=np.nan, mixed_se=np.nan, mixed_ci_lo=np.nan, mixed_ci_hi=np.nan,
                   mixed_p=np.nan, icc=np.nan, converged=False, error=str(e))
    return out


def center_within(df, cols, group: str = 'subject_id'):
    """
    Split each column into a between-subject part (`<col>_b`, the subject's
    mean) and a within-subject part (`<col>_w`, the deviation from it). A
    slope on `<col>_w` in a mixed model is a purely within-subject effect: it
    compares a speaker's own breath groups or sentences with each other.
    """
    import pandas as pd
    out = pd.DataFrame(df).copy()
    for c in cols:
        m = out.groupby(group)[c].transform('mean')
        out[c + '_b'] = m
        out[c + '_w'] = out[c] - m
    return out


def mixed_effects_table(df, formula: str, group: str = 'subject_id',
                        re_formula: Optional[str] = None):
    """
    Fixed effects of a linear mixed model with a random intercept per subject
    (and optional random slopes, `re_formula`, e.g. "~speech_dur_w").

    Returns a DataFrame with one row per fixed term: estimate, se, 95 % CI, p,
    plus n_obs, n_subjects and whether the fit converged. Rows with a missing
    value in any variable of the formula are dropped first.
    """
    import re
    import warnings
    import pandas as pd
    import statsmodels.formula.api as smf
    names = set(re.findall(r'[A-Za-z_]\w*', formula.replace('C(', ' ')))
    if re_formula:
        names |= set(re.findall(r'[A-Za-z_]\w*', re_formula))
    cols = [c for c in names if c in pd.DataFrame(df).columns] + [group]
    d = pd.DataFrame(df)[list(dict.fromkeys(cols))].dropna()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit = smf.mixedlm(formula, d, groups=d[group], re_formula=re_formula).fit(reml=True)
    ci = fit.conf_int()
    fe = [k for k in fit.fe_params.index]
    return pd.DataFrame(dict(
        term=fe, estimate=[float(fit.fe_params[k]) for k in fe],
        se=[float(fit.bse[k]) for k in fe],
        ci_lo=[float(ci.loc[k, 0]) for k in fe], ci_hi=[float(ci.loc[k, 1]) for k in fe],
        p=[float(fit.pvalues[k]) for k in fe],
        n_obs=len(d), n_subjects=int(d[group].nunique()), converged=bool(fit.converged)))


def holm(pvalues):
    """Holm-adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def _fixed_columns(fixed: Optional[str]):
    """Column names used in a simple patsy term such as 'C(task, Sum)' or 'age'."""
    if not fixed:
        return []
    import re
    names = re.findall(r'C\(\s*([A-Za-z_]\w*)', fixed)
    rest = re.sub(r'C\([^)]*\)', ' ', fixed)
    names += [w for w in re.findall(r'[A-Za-z_]\w*', rest)]
    return names
