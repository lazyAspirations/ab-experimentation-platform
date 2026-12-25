"""Deterministic consistent-hash assignment for online A/B experiments."""

from __future__ import annotations

import hashlib


def _hash_to_unit_interval(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return bucket / float(1 << 64)


def assign_variant(
    entity_id: str,
    experiment_id: str,
    traffic_percent: float = 100.0,
    treatment_share: float = 0.5,
    salt: str = "v1",
) -> str | None:
    """Assign an entity deterministically to control, treatment, or unexposed (None)."""
    if not (0.0 <= traffic_percent <= 100.0):
        raise ValueError("traffic_percent must be between 0 and 100.")
    if not (0.0 <= treatment_share <= 1.0):
        raise ValueError("treatment_share must be between 0 and 1.")

    enroll_u = _hash_to_unit_interval(f"enroll:{salt}:{experiment_id}:{entity_id}")
    if enroll_u * 100.0 >= traffic_percent:
        return None

    variant_u = _hash_to_unit_interval(f"variant:{salt}:{experiment_id}:{entity_id}")
    return "treatment" if variant_u < treatment_share else "control"
