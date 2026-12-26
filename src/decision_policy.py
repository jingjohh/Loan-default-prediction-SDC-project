"""Centralized decision policy for official loan-default predictions.

Single source of truth for turning model scores into official predictions and
for describing the threshold/calibration contract in JSON artifacts.

Official decision space is the raw model probability:
prediction_official = 1 if probability_raw >= threshold_raw else 0.
The Platt-calibrated probability and its derived threshold are reported for
consumers that want calibrated risk scores; monotonicity (Platt slope > 0)
must hold so that calibration never changes the ranking.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

POLICY_VERSION = "1.0"
POLICY_NAME = "max_f1_subject_to_recall_floor"
DECISION_RULE = "probability >= threshold"
DECISION_THRESHOLD_SPACE = "raw_probability"
CALIBRATION_CLIP_LOW = 1e-7
CALIBRATION_CLIP_HIGH = 1.0 - 1e-7

_REQUIRED_POLICY_KEYS = (
    "policy_version",
    "policy_name",
    "decision_rule",
    "decision_threshold_space",
    "threshold_raw",
    "threshold_calibrated",
)


def _as_1d_float(values: Iterable[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size and not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def apply_policy(probability: Iterable[float], threshold: float) -> np.ndarray:
    """Apply the official decision rule probability >= threshold.

    Raises on non-finite probabilities or threshold; this is the only function
    used to create official predictions in training, evaluation and adapters.
    """
    prob = _as_1d_float(probability, "probability")
    value = float(threshold)
    if not math.isfinite(value):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    return (prob >= value).astype(np.int64)


def validate_platt(platt: dict[str, Any] | None) -> dict[str, float] | None:
    """Validate Platt parameters and require a strictly increasing mapping."""
    if platt is None:
        return None
    a = float(platt["a"])
    b = float(platt["b"])
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("Platt parameters must be finite")
    if a <= 0:
        raise ValueError(f"Platt slope 'a' must be > 0 to preserve probability ordering, got {a!r}")
    return {"a": a, "b": b}


def _apply_platt_value(value: float, a: float, b: float) -> float:
    clipped = min(max(float(value), CALIBRATION_CLIP_LOW), CALIBRATION_CLIP_HIGH)
    logit = math.log(clipped / (1.0 - clipped))
    return float(1.0 / (1.0 + math.exp(-(a * logit + b))))


def platt_threshold(raw_threshold: float, platt: dict[str, Any]) -> float:
    """Derive the calibrated threshold corresponding to a raw threshold."""
    validated = validate_platt(platt)
    assert validated is not None
    raw = float(raw_threshold)
    if not math.isfinite(raw):
        raise ValueError(f"raw threshold must be finite, got {raw_threshold!r}")
    return _apply_platt_value(raw, validated["a"], validated["b"])


def build_policy(
    threshold_info: dict[str, Any],
    platt: dict[str, Any] | None = None,
    model_version: str | None = None,
    artifact_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Build the serializable policy payload shared by batch and streaming."""
    validated_platt = validate_platt(platt)
    threshold_raw = float(threshold_info["primary_threshold"])
    if not math.isfinite(threshold_raw):
        raise ValueError(f"raw threshold must be finite, got {threshold_info['primary_threshold']!r}")
    threshold_calibrated = (
        platt_threshold(threshold_raw, validated_platt) if validated_platt is not None else threshold_raw
    )
    policy: dict[str, Any] = {
        "policy_version": POLICY_VERSION,
        "policy_name": str(threshold_info.get("primary_policy", POLICY_NAME)),
        "decision_rule": DECISION_RULE,
        "decision_threshold_space": DECISION_THRESHOLD_SPACE,
        "threshold_raw": threshold_raw,
        "threshold_calibrated": threshold_calibrated,
        "recall_floor": threshold_info.get("recall_floor"),
        "cost_fn": threshold_info.get("cost_fn"),
        "cost_fp": threshold_info.get("cost_fp"),
        "primary_policy_feasible": threshold_info.get("primary_policy_feasible"),
        "calibration": (
            {
                "platt": validated_platt,
                "clipped_bounds": [CALIBRATION_CLIP_LOW, CALIBRATION_CLIP_HIGH],
            }
            if validated_platt is not None
            else None
        ),
        "model_version": model_version,
        "artifact_fingerprint": artifact_fingerprint,
    }
    validate_policy(policy)
    return policy


def validate_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """Validate a loaded policy payload; raise ValueError if inconsistent."""
    if not isinstance(policy, dict):
        raise ValueError("policy must be a JSON object")
    missing = [key for key in _REQUIRED_POLICY_KEYS if key not in policy]
    if missing:
        raise ValueError(f"policy is missing required keys: {missing}")
    if policy["policy_version"] != POLICY_VERSION:
        raise ValueError(
            f"unsupported policy_version {policy['policy_version']!r}; expected {POLICY_VERSION!r}"
        )
    if policy["decision_rule"] != DECISION_RULE:
        raise ValueError(f"unsupported decision_rule {policy['decision_rule']!r}")
    if policy["decision_threshold_space"] != DECISION_THRESHOLD_SPACE:
        raise ValueError(
            f"unsupported decision_threshold_space {policy['decision_threshold_space']!r}; "
            f"expected {DECISION_THRESHOLD_SPACE!r}"
        )
    threshold_raw = float(policy["threshold_raw"])
    threshold_calibrated = float(policy["threshold_calibrated"])
    if not math.isfinite(threshold_raw) or not math.isfinite(threshold_calibrated):
        raise ValueError("policy thresholds must be finite")
    calibration = policy.get("calibration")
    if calibration is not None:
        platt = validate_platt(calibration.get("platt"))
        assert platt is not None
        expected = platt_threshold(threshold_raw, platt)
        if not math.isclose(threshold_calibrated, expected, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "threshold_calibrated does not match the Platt transform of threshold_raw: "
                f"{threshold_calibrated!r} vs {expected!r}"
            )
    elif not math.isclose(threshold_calibrated, threshold_raw, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("threshold_calibrated must equal threshold_raw when no calibration is configured")
    return policy


def boundary_equivalence(
    raw_probability: Iterable[float],
    policy: dict[str, Any],
    max_examples: int = 5,
) -> dict[str, Any]:
    """Compare raw-space and calibrated-space decisions on a probability set.

    Returns the mismatch count and a few example indices. Official predictions
    always follow decision_threshold_space (raw probability).
    """
    validate_policy(policy)
    prob = _as_1d_float(raw_probability, "raw_probability")
    raw_decision = apply_policy(prob, float(policy["threshold_raw"]))
    calibration = policy.get("calibration")
    if calibration is None or calibration.get("platt") is None:
        return {"calibration_present": False, "n": int(prob.size), "mismatches": 0, "examples": []}
    platt = validate_platt(calibration["platt"])
    assert platt is not None
    clipped = np.clip(prob, CALIBRATION_CLIP_LOW, CALIBRATION_CLIP_HIGH)
    calibrated = 1.0 / (1.0 + np.exp(-(platt["a"] * np.log(clipped / (1.0 - clipped)) + platt["b"])))
    calibrated_decision = apply_policy(calibrated, float(policy["threshold_calibrated"]))
    mismatches = np.flatnonzero(raw_decision != calibrated_decision)
    return {
        "calibration_present": True,
        "n": int(prob.size),
        "mismatches": int(mismatches.size),
        "examples": [int(index) for index in mismatches[:max_examples]],
    }
