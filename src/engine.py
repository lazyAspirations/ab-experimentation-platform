"""Automated rollout decision engine combining SRM, frequentist, and Bayesian checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.stats import (
    bayesian_conversion_ab,
    check_srm,
    holm_bonferroni,
    two_proportion_z_test,
    welch_t_test,
)


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    expected_treatment_share: float = 0.5
    min_samples_per_variant: int = 200
    alpha: float = 0.05
    srm_alpha: float = 0.001
    max_latency_regression_ms: float = 10.0


def evaluate_experiment(
    events: list[dict[str, Any]],
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Evaluate telemetry logs and emit an automated rollout recommendation."""
    control = [e for e in events if e["variant"] == "control"]
    treatment = [e for e in events if e["variant"] == "treatment"]

    n_c, n_t = len(control), len(treatment)
    if n_c == 0 or n_t == 0:
        return {
            "experiment_id": config.experiment_id,
            "decision": "HOLD_UNDERPOWERED",
            "reason": "One or both variants have zero observations.",
        }

    srm = check_srm(
        n_control=n_c,
        n_treatment=n_t,
        expected_treatment_share=config.expected_treatment_share,
        alpha=config.srm_alpha,
    )
    if srm["srm_detected"]:
        return {
            "experiment_id": config.experiment_id,
            "decision": "HOLD_SRM_DETECTED",
            "srm": srm,
        }

    if n_c < config.min_samples_per_variant or n_t < config.min_samples_per_variant:
        return {
            "experiment_id": config.experiment_id,
            "decision": "HOLD_UNDERPOWERED",
            "srm": srm,
            "min_samples_required": config.min_samples_per_variant,
        }

    conv_c = sum(int(e["converted"]) for e in control)
    conv_t = sum(int(e["converted"]) for e in treatment)
    lat_c = [float(e["latency_ms"]) for e in control]
    lat_t = [float(e["latency_ms"]) for e in treatment]

    conversion_res = two_proportion_z_test(conv_c, n_c, conv_t, n_t, alpha=config.alpha)
    latency_res = welch_t_test(lat_c, lat_t, alpha=config.alpha)
    adjusted = holm_bonferroni(
        {"conversion": conversion_res["p_value"], "latency_ms": latency_res["p_value"]},
        alpha=config.alpha,
    )
    bayes = bayesian_conversion_ab(conv_c, n_c, conv_t, n_t)

    latency_regressed = (
        adjusted["latency_ms"]["rejected"]
        and latency_res["diff"] > config.max_latency_regression_ms
    )
    conversion_won = adjusted["conversion"]["rejected"] and conversion_res["diff"] > 0.0

    if latency_regressed:
        decision = "ROLLBACK_GUARDRAIL_FAIL"
    elif conversion_won:
        decision = "SHIP_TREATMENT"
    else:
        decision = "KEEP_CONTROL"

    return {
        "experiment_id": config.experiment_id,
        "decision": decision,
        "srm": srm,
        "primary_conversion": conversion_res,
        "guardrail_latency_ms": latency_res,
        "holm_bonferroni": adjusted,
        "bayesian": bayes,
    }
