"""Tests for the evaluation utilities."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import evaluation


def _separable(seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * 300 + [1] * 100)
    prob = np.concatenate([rng.uniform(0.0, 0.4, 300), rng.uniform(0.6, 1.0, 100)])
    return y, prob


def test_metric_suite_known_values():
    metrics = evaluation.metric_suite([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], threshold=0.5)
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 1, "tp": 1}
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 / 3, rel=1e-6)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["expected_cost"] == pytest.approx((1 * 5 + 0 * 1) / 4)


def test_choose_thresholds_respects_recall_floor():
    y, prob = _separable()
    info = evaluation.choose_thresholds(y, prob, recall_floor=0.6, cost_fn=5, cost_fp=1)
    chosen = info["candidates"]["primary_f1_recall_floor"]
    assert chosen["recall"] >= 0.6
    assert 0.0 <= info["primary_threshold"] <= 1.0
    assert set(info["candidates"]) == {"primary_f1_recall_floor", "cost_optimal", "youden_j", "default_0.5"}
    # Cost-optimal never costs more than the arbitrary 0.5 default.
    assert info["candidates"]["cost_optimal"]["expected_cost"] <= info["candidates"]["default_0.5"]["expected_cost"]


def test_choose_thresholds_cost_ratio_matters():
    y, prob = _separable()
    cheap_fn = evaluation.choose_thresholds(y, prob, recall_floor=0.6, cost_fn=1, cost_fp=1)
    pricey_fn = evaluation.choose_thresholds(y, prob, recall_floor=0.6, cost_fn=50, cost_fp=1)
    assert pricey_fn["candidates"]["cost_optimal"]["threshold"] <= cheap_fn["candidates"]["cost_optimal"]["threshold"]


def test_bootstrap_ci_brackets_point_estimate():
    y, prob = _separable()
    ci = evaluation.bootstrap_ci(y, prob, threshold=0.5, iters=100, seed=42)
    for metric in ("pr_auc", "roc_auc", "f1", "recall", "precision"):
        assert ci[metric]["ci_low"] <= ci[metric]["mean"] <= ci[metric]["ci_high"]


def test_calibration_table_covers_all_rows():
    y, prob = _separable()
    table = evaluation.calibration_table(y, prob, bins=8)
    assert table["n"].sum() == len(y)
    assert table["observed_rate"].between(0, 1).all()
    assert (table["ci_low"] <= table["observed_rate"]).all()


def test_lift_table_deciles():
    y, prob = _separable()
    table = evaluation.lift_table(y, prob, bins=10)
    assert list(table["decile"]) == list(range(1, 11))
    assert table["n"].sum() == len(y)
    assert table["cumulative_capture"].iloc[-1] == pytest.approx(1.0)
    assert table["lift"].iloc[0] > table["lift"].iloc[-1]


def _frame():
    rng = np.random.default_rng(1)
    n = 400
    frame = pd.DataFrame(
        {
            "Default": rng.integers(0, 2, n),
            "probability_default": rng.uniform(0, 1, n),
            "Education": rng.choice(["PhD", "Master's"], n),
            "EmploymentType": rng.choice(["Full-time", "Part-time"], n),
        }
    )
    return frame


def test_segment_metrics_and_fairness_report():
    frame = _frame()
    segments = evaluation.segment_metrics(frame, "Education", threshold=0.5)
    assert set(segments["level"]) == {"PhD", "Master's"}
    assert segments["n"].sum() == len(frame)

    fairness = evaluation.fairness_report(frame, ["Education", "EmploymentType"], threshold=0.5)
    assert set(fairness) == {"Education", "EmploymentType"}
    for payload in fairness.values():
        assert 0 <= payload["disparate_impact_ratio"] <= 1
        assert isinstance(payload["passes_80_percent_rule"], bool)


def test_fairness_flags_biased_model():
    frame = pd.DataFrame(
        {
            "Default": [1] * 50 + [0] * 50 + [1] * 50 + [0] * 50,
            "probability_default": [0.9] * 100 + [0.1] * 100,
            "Group": ["A"] * 100 + ["B"] * 100,
        }
    )
    report = evaluation.fairness_report(frame, ["Group"], threshold=0.5)
    assert report["Group"]["disparate_impact_ratio"] == pytest.approx(0.0, abs=1e-9) or report["Group"]["disparate_impact_ratio"] == 0.0
    assert report["Group"]["passes_80_percent_rule"] is False


def test_error_profile_outcomes():
    frame = pd.DataFrame(
        {
            "Default": [1, 0, 1, 0],
            "probability_default": [0.9, 0.8, 0.2, 0.1],
            "Age": [30, 40, 50, 60],
            "Education": ["PhD"] * 4,
        }
    )
    profile = evaluation.error_profile(frame, ["Age"], ["Education"], threshold=0.5)
    assert profile["outcome_counts"] == {"TP": 1, "FP": 1, "FN": 1, "TN": 1}
    assert "smd_FN_vs_TN" in profile["numeric"].columns
    assert len(profile["categorical"]) == 1


def test_fit_platt_improves_miscalibration():
    rng = np.random.default_rng(0)
    n = 20_000
    scores = rng.uniform(0.05, 0.95, n)
    true_probability = 1 / (1 + np.exp(-(0.5 * np.log(scores / (1 - scores)))))
    y = rng.binomial(1, true_probability)
    platt = evaluation.fit_platt(y, scores)
    calibrated = evaluation.apply_platt(scores, platt["a"], platt["b"])
    brier_before = np.mean((scores - y) ** 2)
    brier_after = np.mean((calibrated - y) ** 2)
    assert brier_after < brier_before
    assert 0.3 < platt["a"] < 0.8  # recovers the overconfident scaling


def test_fit_platt_requires_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        evaluation.fit_platt([0, 0, 0], [0.1, 0.2, 0.3])


def test_figures_and_json_are_written(tmp_path):
    y, prob = _separable()
    threshold = 0.5
    metrics = evaluation.metric_suite(y, prob, threshold)
    frame = pd.DataFrame({"Default": y, "probability_default": prob})
    calibration = evaluation.calibration_table(y, prob)

    paths = [
        evaluation.plot_pr_curve(y, prob, threshold, tmp_path / "pr.png"),
        evaluation.plot_roc_curve(y, prob, tmp_path / "roc.png"),
        evaluation.plot_calibration(calibration, tmp_path / "cal.png"),
        evaluation.plot_confusion(metrics, tmp_path / "cm.png"),
        evaluation.plot_score_distribution(frame, threshold, tmp_path / "dist.png"),
    ]
    for path in paths:
        assert (tmp_path / path.split("\\")[-1].split("/")[-1]).stat().st_size > 0

    payload_path = evaluation.save_json({"a": 1}, tmp_path / "payload.json")
    assert json.loads(open(payload_path, encoding="utf-8").read()) == {"a": 1}
