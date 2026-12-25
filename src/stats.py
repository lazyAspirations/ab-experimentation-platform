"""Statistical tests and Bayesian risk calculations for A/B experimentation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm, t, ttest_ind


def check_srm(
    n_control: int,
    n_treatment: int,
    expected_treatment_share: float = 0.5,
    alpha: float = 0.001,
) -> dict[str, Any]:
    """Check Sample Ratio Mismatch via exact 1-df chi-square goodness-of-fit."""
    total = n_control + n_treatment
    if total <= 0 or not (0.0 < expected_treatment_share < 1.0):
        raise ValueError("Positive total count and open-interval share required.")

    exp_treatment = total * expected_treatment_share
    exp_control = total * (1.0 - expected_treatment_share)

    chi2 = (
        ((n_control - exp_control) ** 2) / exp_control
        + ((n_treatment - exp_treatment) ** 2) / exp_treatment
    )
    p_value = math.erfc(math.sqrt(chi2 / 2.0))

    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "observed_treatment_share": round(n_treatment / total, 4),
        "expected_treatment_share": expected_treatment_share,
        "chi2_stat": round(float(chi2), 4),
        "p_value": round(float(p_value), 8),
        "srm_detected": bool(p_value < alpha),
    }


def two_proportion_z_test(
    conv_control: int,
    n_control: int,
    conv_treatment: int,
    n_treatment: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two-sided pooled z-test for conversion rate differences with unpooled CI."""
    if n_control <= 0 or n_treatment <= 0:
        raise ValueError("Variant sample sizes must be positive.")
    if not (0 <= conv_control <= n_control and 0 <= conv_treatment <= n_treatment):
        raise ValueError("Conversions must be within [0, sample_size].")

    p_c = conv_control / n_control
    p_t = conv_treatment / n_treatment
    diff = p_t - p_c

    p_pool = (conv_control + conv_treatment) / (n_control + n_treatment)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_control + 1.0 / n_treatment))
    if se_pool == 0.0:
        z_stat = 0.0
        p_value = 1.0
    else:
        z_stat = diff / se_pool
        p_value = math.erfc(abs(z_stat) / math.sqrt(2.0))

    se_unpooled = math.sqrt(
        (p_c * (1.0 - p_c)) / n_control + (p_t * (1.0 - p_t)) / n_treatment
    )
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled

    return {
        "control_rate": round(float(p_c), 5),
        "treatment_rate": round(float(p_t), 5),
        "diff": round(float(diff), 5),
        "relative_lift": round(float(diff / p_c), 4) if p_c > 0 else None,
        "ci_95_diff": [round(float(ci_low), 5), round(float(ci_high), 5)],
        "z_stat": round(float(z_stat), 4),
        "p_value": round(float(p_value), 8),
    }


def welch_t_test(
    control_values: list[float] | np.ndarray,
    treatment_values: list[float] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two-sided Welch's t-test for continuous guardrails (e.g., latency in ms)."""
    c = np.asarray(control_values, dtype=float)
    tr = np.asarray(treatment_values, dtype=float)
    if c.size < 2 or tr.size < 2:
        raise ValueError("Each variant needs at least 2 observations for Welch's t-test.")

    mean_c = float(np.mean(c))
    mean_t = float(np.mean(tr))
    diff = mean_t - mean_c

    var_c = float(np.var(c, ddof=1))
    var_t = float(np.var(tr, ddof=1))
    if var_c == 0.0 and var_t == 0.0:
        return {
            "control_mean": round(mean_c, 4),
            "treatment_mean": round(mean_t, 4),
            "diff": round(diff, 4),
            "ci_95_diff": [round(diff, 4), round(diff, 4)],
            "t_stat": 0.0,
            "df": float(c.size + tr.size - 2),
            "p_value": 1.0 if diff == 0.0 else 0.0,
        }

    res = ttest_ind(tr, c, equal_var=False)
    se_sq = var_c / c.size + var_t / tr.size
    df_denom = ((var_c / c.size) ** 2) / (c.size - 1) + ((var_t / tr.size) ** 2) / (tr.size - 1)
    df = (se_sq ** 2) / df_denom
    t_crit = float(t.ppf(1.0 - alpha / 2.0, df))
    se = math.sqrt(se_sq)

    return {
        "control_mean": round(mean_c, 4),
        "treatment_mean": round(mean_t, 4),
        "diff": round(diff, 4),
        "ci_95_diff": [round(diff - t_crit * se, 4), round(diff + t_crit * se, 4)],
        "t_stat": round(float(res.statistic), 4),
        "df": round(float(df), 2),
        "p_value": round(float(res.pvalue), 8),
    }


def holm_bonferroni(
    p_values: dict[str, float],
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply step-down Holm-Bonferroni correction across multiple metrics."""
    m = len(p_values)
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])

    results: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True

    for idx, (metric_name, p_val) in enumerate(sorted_items):
        adj = min(1.0, (m - idx) * p_val)
        running_max = max(running_max, adj)
        if still_rejecting and running_max <= alpha:
            rejected = True
        else:
            rejected = False
            still_rejecting = False

        results[metric_name] = {
            "raw_p_value": round(float(p_val), 8),
            "adjusted_p_value": round(float(running_max), 8),
            "rejected": rejected,
        }
    return results


def bayesian_conversion_ab(
    conv_control: int,
    n_control: int,
    conv_treatment: int,
    n_treatment: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    num_samples: int = 50000,
    seed: int = 42,
) -> dict[str, float]:
    """Posterior Beta-Binomial win probability and expected loss."""
    rng = np.random.default_rng(seed)
    samples_c = rng.beta(
        prior_alpha + conv_control,
        prior_beta + (n_control - conv_control),
        size=num_samples,
    )
    samples_t = rng.beta(
        prior_alpha + conv_treatment,
        prior_beta + (n_treatment - conv_treatment),
        size=num_samples,
    )
    return {
        "prob_treatment_better": round(float(np.mean(samples_t > samples_c)), 4),
        "expected_loss_choosing_treatment": round(
            float(np.mean(np.maximum(samples_c - samples_t, 0.0))), 6
        ),
        "expected_loss_choosing_control": round(
            float(np.mean(np.maximum(samples_t - samples_c, 0.0))), 6
        ),
    }
