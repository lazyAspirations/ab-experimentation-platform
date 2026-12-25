"""Run reproducible online-experiment scenarios: win, SRM bug, and latency regression."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from src.engine import ExperimentConfig, evaluate_experiment
from src.router import assign_variant


def _generate_scenario(
    experiment_id: str,
    n_users: int,
    conv_control: float,
    conv_treatment: float,
    lat_control_ms: float,
    lat_treatment_ms: float,
    drop_treatment_prob: float = 0.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    events: list[dict[str, Any]] = []

    for i in range(n_users):
        variant = assign_variant(f"user_{i}", experiment_id=experiment_id)
        if variant is None:
            continue
        if variant == "treatment" and rng.random() < drop_treatment_prob:
            continue

        conv_prob = conv_treatment if variant == "treatment" else conv_control
        lat_mean = lat_treatment_ms if variant == "treatment" else lat_control_ms

        events.append(
            {
                "entity_id": f"user_{i}",
                "variant": variant,
                "converted": int(rng.random() < conv_prob),
                "latency_ms": round(float(max(1.0, rng.normal(lat_mean, 5.0))), 2),
            }
        )
    return events


def main() -> None:
    scenarios = [
        (
            "healthy_win",
            dict(n_users=3000, conv_control=0.10, conv_treatment=0.14, lat_control_ms=45.0, lat_treatment_ms=45.0, seed=10),
        ),
        (
            "srm_broken_router",
            dict(n_users=3000, conv_control=0.10, conv_treatment=0.14, lat_control_ms=45.0, lat_treatment_ms=45.0, drop_treatment_prob=0.25, seed=20),
        ),
        (
            "latency_regression",
            dict(n_users=3000, conv_control=0.10, conv_treatment=0.14, lat_control_ms=45.0, lat_treatment_ms=80.0, seed=30),
        ),
    ]

    for exp_id, kwargs in scenarios:
        events = _generate_scenario(experiment_id=exp_id, **kwargs)
        result = evaluate_experiment(events, ExperimentConfig(experiment_id=exp_id))
        print(f"=== {exp_id} ===")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
