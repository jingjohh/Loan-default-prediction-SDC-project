"""Tests for the centralized decision policy."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import decision_policy


def _threshold_info(threshold=0.4):
    return {
        "primary_threshold": threshold,
        "primary_policy": "max F1 subject to recall >= 0.6",
        "recall_floor": 0.6,
        "cost_fn": 5.0,
        "cost_fp": 1.0,
        "primary_policy_feasible": True,
    }


def test_apply_policy_threshold_boundary_is_inclusive():
    decisions = decision_policy.apply_policy([0.39, 0.4, 0.41], 0.4)
    assert decisions.tolist() == [0, 1, 1]


def test_apply_policy_rejects_nonfinite_inputs():
    with pytest.raises(ValueError, match="non-finite"):
        decision_policy.apply_policy([0.2, float("nan")], 0.4)
    with pytest.raises(ValueError, match="non-finite"):
        decision_policy.apply_policy([0.2, float("inf")], 0.4)
    with pytest.raises(ValueError, match="threshold must be finite"):
        decision_policy.apply_policy([0.2], float("nan"))


def test_validate_platt_requires_positive_slope():
    assert decision_policy.validate_platt(None) is None
    assert decision_policy.validate_platt({"a": 1.2, "b": -2.0}) == {"a": 1.2, "b": -2.0}
    with pytest.raises(ValueError, match="must be > 0"):
        decision_policy.validate_platt({"a": 0.0, "b": -2.0})
    with pytest.raises(ValueError, match="must be > 0"):
        decision_policy.validate_platt({"a": -1.0, "b": -2.0})
    with pytest.raises(ValueError, match="finite"):
        decision_policy.validate_platt({"a": float("nan"), "b": 0.0})


def test_platt_threshold_is_monotonic_and_matches_formula():
    platt = {"a": 1.3, "b": -2.2}
    low = decision_policy.platt_threshold(0.3, platt)
    high = decision_policy.platt_threshold(0.7, platt)
    assert 0.0 <= low < high <= 1.0
    clipped = min(max(0.5, decision_policy.CALIBRATION_CLIP_LOW), decision_policy.CALIBRATION_CLIP_HIGH)
    expected = 1.0 / (1.0 + math.exp(-(1.3 * math.log(clipped / (1 - clipped)) - 2.2)))
    assert decision_policy.platt_threshold(0.5, platt) == pytest.approx(expected, abs=1e-12)


def test_build_policy_and_validate_roundtrip():
    platt = {"a": 1.1, "b": -1.7}
    policy = decision_policy.build_policy(_threshold_info(0.42), platt, model_version="lr@abc")
    assert policy["policy_version"] == decision_policy.POLICY_VERSION
    assert policy["decision_threshold_space"] == "raw_probability"
    assert policy["threshold_raw"] == 0.42
    assert policy["threshold_calibrated"] == pytest.approx(
        decision_policy.platt_threshold(0.42, platt), abs=1e-12
    )
    assert decision_policy.validate_policy(policy) is policy

    no_cal = decision_policy.build_policy(_threshold_info(0.42), None)
    assert no_cal["threshold_calibrated"] == 0.42


def test_validate_policy_rejects_inconsistent_or_bad_payloads():
    platt = {"a": 1.1, "b": -1.7}
    policy = decision_policy.build_policy(_threshold_info(0.42), platt)
    bad_space = dict(policy, decision_threshold_space="calibrated_probability")
    with pytest.raises(ValueError, match="decision_threshold_space"):
        decision_policy.validate_policy(bad_space)
    bad_threshold = dict(policy)
    bad_threshold["threshold_calibrated"] = float(policy["threshold_calibrated"]) + 0.1
    with pytest.raises(ValueError, match="threshold_calibrated"):
        decision_policy.validate_policy(bad_threshold)
    with pytest.raises(ValueError, match="missing required keys"):
        decision_policy.validate_policy({"policy_version": decision_policy.POLICY_VERSION})
    missing = dict(policy)
    missing.pop("threshold_raw")
    with pytest.raises(ValueError, match="missing required keys"):
        decision_policy.validate_policy(missing)
    nonfinite = dict(policy, threshold_raw=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        decision_policy.validate_policy(nonfinite)


def test_boundary_equivalence_matches_at_threshold_and_counts_interior_mismatches():
    platt = {"a": 1.0, "b": 0.0}
    policy = decision_policy.build_policy(_threshold_info(0.4), platt)
    # At the exact threshold the calibrated transform yields exactly threshold_calibrated,
    # so both decision spaces agree; far from the boundary they also agree.
    probs = np.array([0.1, 0.39, 0.4, 0.41, 0.9])
    report = decision_policy.boundary_equivalence(probs, policy)
    assert report["calibration_present"] is True
    assert report["n"] == 5
    assert report["mismatches"] == 0


def test_boundary_equivalence_without_calibration():
    policy = decision_policy.build_policy(_threshold_info(0.4), None)
    report = decision_policy.boundary_equivalence(np.array([0.2, 0.4, 0.8]), policy)
    assert report["calibration_present"] is False
    assert report["mismatches"] == 0
