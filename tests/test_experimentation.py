"""Unit tests for hashing router, statistical checks, and decision engine."""

from __future__ import annotations

import numpy as np

from src.engine import ExperimentConfig, evaluate_experiment
from src.router import assign_variant
from src.stats import (
    check_srm,
    holm_bonferroni,
    two_proportion_z_test,
    welch_t_test,
)


def test_router_deterministic_and_balanced() -> None:
    first = [assign_variant(f"u_{i}", "exp_1") for i in range(1000)]
    second = [assign_variant(f"u_{i}", "exp_1") for i in range(1000)]
    assert first == second
    treatment_ratio = first.count("treatment") / len(first)
    assert 0.45 <= treatment_ratio <= 0.55


def test_srm_clean_vs_skewed() -> None:
    clean = check_srm(500, 505, expected_treatment_share=0.5)
    assert clean["srm_detected"] is False

    skewed = check_srm(500, 350, expected_treatment_share=0.5)
    assert skewed["srm_detected"] is True


def test_two_proportion_z_test_detects_lift() -> None:
    res = two_proportion_z_test(100, 1000, 150, 1000)
    assert res["diff"] > 0.0
    assert res["p_value"] < 0.01


def test_welch_t_test_detects_regression() -> None:
    rng = np.random.default_rng(1)
    c = rng.normal(45.0, 5.0, 300)
    t = rng.normal(75.0, 5.0, 300)
    res = welch_t_test(c, t)
    assert res["diff"] > 20.0
    assert res["p_value"] < 0.001


def test_holm_bonferroni_controls_family_wise_error() -> None:
    res = holm_bonferroni({"m1": 0.01, "m2": 0.04, "m3": 0.20}, alpha=0.05)
    assert res["m1"]["rejected"] is True
    assert res["m2"]["rejected"] is False
    assert res["m3"]["rejected"] is False


def test_engine_decisions() -> None:
    rng = np.random.default_rng(42)

    underpowered = [
        {"variant": "control", "converted": 0, "latency_ms": 40.0} for _ in range(20)
    ] + [
        {"variant": "treatment", "converted": 1, "latency_ms": 40.0} for _ in range(20)
    ]
    assert evaluate_experiment(underpowered, ExperimentConfig("e_small"))["decision"] == "HOLD_UNDERPOWERED"

    srm_events = [
        {"variant": "control", "converted": 0, "latency_ms": 40.0} for _ in range(500)
    ] + [
        {"variant": "treatment", "converted": 1, "latency_ms": 40.0} for _ in range(350)
    ]
    assert evaluate_experiment(srm_events, ExperimentConfig("e_srm"))["decision"] == "HOLD_SRM_DETECTED"

    def make_arm(variant: str, conv_count: int, n: int, lat_mean: float) -> list[dict]:
        return [
            {
                "variant": variant,
                "converted": 1 if i < conv_count else 0,
                "latency_ms": float(rng.normal(lat_mean, 5.0)),
            }
            for i in range(n)
        ]

    win_events = make_arm("control", 100, 1000, 45.0) + make_arm("treatment", 150, 1000, 45.0)
    assert evaluate_experiment(win_events, ExperimentConfig("e_win"))["decision"] == "SHIP_TREATMENT"

    rollback_events = make_arm("control", 100, 1000, 45.0) + make_arm("treatment", 150, 1000, 75.0)
    assert evaluate_experiment(rollback_events, ExperimentConfig("e_rb"))["decision"] == "ROLLBACK_GUARDRAIL_FAIL"
