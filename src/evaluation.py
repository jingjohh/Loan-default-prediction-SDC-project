"""Model evaluation utilities.

Everything in this module operates on a collected prediction table
(``y_true`` / ``y_prob``), which keeps it fast and unit-testable. The Spark
side only produces predictions; all statistics and figures are computed here.

Contents
--------
* threshold policy (F1 with a recall floor, cost-optimal, Youden-J),
* metric suite (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier,
  log-loss, KS, confusion matrix, expected cost, lift),
* bootstrap confidence intervals,
* calibration table and reliability diagram,
* segment metrics and fairness analysis (disparate impact / equal opportunity),
* error profiling (FP/FN vs TP/TN),
* the evaluation figures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .eda import wilson_ci


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


# ---------------------------------------------------------------------------
# Threshold policy
# ---------------------------------------------------------------------------


def _validate_threshold_inputs(
    y_true: Iterable[float], y_prob: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError("y_true and y_prob must be one-dimensional")
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob must be non-empty and have the same length")
    if not np.isfinite(yp).all():
        raise ValueError("y_prob contains non-finite values")
    if not np.isin(yt, (0.0, 1.0)).all():
        raise ValueError("y_true must be binary (0/1)")
    return yt.astype(int), yp.astype(float)


def _metrics_from_pred(
    y_true: np.ndarray,
    predicted: np.ndarray,
    threshold: float,
    cost_fn: float,
    cost_fp: float,
) -> dict[str, float]:
    predicted = np.asarray(predicted, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    n = len(y_true)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    # Zero true positives means zero F1 (0 * undef precision is still no overlap),
    # never NaN; otherwise the harmonic mean in count form avoids 0/0.
    f1 = float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": _safe_divide(tn, tn + fp),
        "expected_cost": float(fn * cost_fn + fp * cost_fp) / n,
        "predicted_positive_rate": float(predicted.mean()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _metrics_at(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, cost_fn: float, cost_fp: float) -> dict[str, float]:
    predicted = y_prob >= float(threshold)
    return _metrics_from_pred(y_true, predicted, threshold, cost_fn, cost_fp)


def choose_thresholds(
    y_true: Iterable[float],
    y_prob: Iterable[float],
    recall_floor: float = 0.60,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> dict[str, Any]:
    """Select operating thresholds.

    Primary policy: max F1 subject to recall >= recall_floor on validation.
    Alternative cost policy: exhaustive sweep over every unique score
    (tie-safe, predicting positive iff prob >= threshold) plus the
    all-negative and all-positive endpoints.
    """
    y_true_arr, y_prob_arr = _validate_threshold_inputs(y_true, y_prob)
    if not 0.0 <= float(recall_floor) <= 1.0:
        raise ValueError("recall_floor must be in [0, 1]")
    if float(cost_fn) < 0 or float(cost_fp) < 0:
        raise ValueError("cost_fn and cost_fp must be non-negative")

    precision, recall, thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    if len(thresholds) == 0:
        primary = 0.5
        primary_feasible = False
        primary_fallback = True
    else:
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )
        feasible = recall >= recall_floor
        primary_feasible = bool(feasible.any())
        if primary_feasible:
            primary_idx = int(np.argmax(np.where(feasible, f1, -1.0)))
            primary_fallback = False
        else:
            # Documented fallback: unconstrained max F1, explicitly flagged in JSON.
            primary_idx = int(np.argmax(f1))
            primary_fallback = True
        primary = float(thresholds[primary_idx])

    # Cost-optimal threshold: sweep unique score groups (never split ties) and
    # include the all-negative and all-positive endpoints.
    unique_scores, inverse = np.unique(y_prob_arr, return_inverse=True)
    group_pos = np.bincount(inverse, weights=y_true_arr, minlength=len(unique_scores))
    group_neg = np.bincount(inverse, weights=1 - y_true_arr, minlength=len(unique_scores))
    cumulative_pos = np.cumsum(group_pos[::-1])[::-1]
    cumulative_neg = np.cumsum(group_neg[::-1])[::-1]
    n = float(len(y_true_arr))
    total_pos = float(y_true_arr.sum())
    total_neg = float(n - total_pos)
    costs = ((total_pos - cumulative_pos) * cost_fn + cumulative_neg * cost_fp) / n
    all_negative_threshold = float(np.nextafter(unique_scores[-1], np.inf))
    all_positive_threshold = float(np.nextafter(unique_scores[0], -np.inf))
    cost_candidates: list[tuple[float, float, str]] = [
        (float(costs[index]), float(unique_scores[index]), "interior")
        for index in range(len(unique_scores))
    ]
    cost_candidates.append((float(total_pos * cost_fn / n), all_negative_threshold, "all_negative"))
    cost_candidates.append((float(total_neg * cost_fp / n), all_positive_threshold, "all_positive"))
    # Deterministic tie-break: lower cost, then higher threshold (fewer alerts).
    best_cost, cost_threshold, cost_endpoint = min(cost_candidates, key=lambda item: (item[0], -item[1]))

    fpr, tpr, roc_thresholds = roc_curve(y_true_arr, y_prob_arr)
    youden_idx = int(np.argmax(tpr - fpr))
    youden_threshold = float(roc_thresholds[youden_idx]) if youden_idx < len(roc_thresholds) else 0.5

    candidates = {
        "primary_f1_recall_floor": _metrics_at(y_true_arr, y_prob_arr, primary, cost_fn, cost_fp),
        "cost_optimal": _metrics_at(y_true_arr, y_prob_arr, cost_threshold, cost_fn, cost_fp),
        "youden_j": _metrics_at(y_true_arr, y_prob_arr, youden_threshold, cost_fn, cost_fp),
        "default_0.5": _metrics_at(y_true_arr, y_prob_arr, 0.5, cost_fn, cost_fp),
    }
    return {
        "primary_threshold": primary,
        "primary_policy": f"max F1 subject to recall >= {recall_floor}",
        "primary_policy_feasible": primary_feasible,
        "primary_policy_fallback": primary_fallback,
        "recall_floor": recall_floor,
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
        "cost_optimal_threshold": cost_threshold,
        "cost_optimal_endpoint": cost_endpoint,
        "cost_optimal_optimized_cost": best_cost,
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Metric suite
# ---------------------------------------------------------------------------


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def metric_suite(
    y_true: Iterable[float],
    y_prob: Iterable[float],
    threshold: float,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
    y_pred: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Full classification metric suite at a fixed threshold.

    When y_pred is supplied, classification metrics come from those exact
    labels (used to prove they match the official policy artifact). Otherwise
    y_pred is y_prob >= threshold.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob must be non-empty, one-dimensional and the same length")
    if not np.isfinite(yp).all():
        raise ValueError("y_prob contains non-finite values")
    if y_pred is None:
        predicted = yp >= float(threshold)
    else:
        candidate = np.asarray(y_pred, dtype=int)
        if candidate.ndim != 1 or len(candidate) != len(yt) or not np.isin(candidate, (0, 1)).all():
            raise ValueError("y_pred must be binary and the same length as y_true")
        predicted = candidate.astype(bool)
    at = _metrics_from_pred(yt, predicted, threshold, cost_fn, cost_fp)
    return {
        "n": int(len(yt)),
        "prevalence": float(yt.mean()),
        "threshold": float(threshold),
        "accuracy": float(np.mean(predicted == yt)),
        "precision": at["precision"],
        "recall": at["recall"],
        "f1": at["f1"],
        "specificity": at["specificity"],
        "roc_auc": float(roc_auc_score(yt, yp)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
        "log_loss": float(log_loss(yt, np.clip(yp, 1e-12, 1 - 1e-12))),
        "ks": ks_statistic(yt, yp),
        "expected_cost": at["expected_cost"],
        "predicted_positive_rate": at["predicted_positive_rate"],
        "confusion_matrix": {"tn": at["tn"], "fp": at["fp"], "fn": at["fn"], "tp": at["tp"]},
    }


METRIC_DEFINITIONS: dict[str, str] = {
    "cv_pr_auc": "Spark BinaryClassificationEvaluator areaUnderPR (mean across out-of-fold validation folds)",
    "cv_pr_auc_spark_areaUnderPR": "Spark BinaryClassificationEvaluator areaUnderPR (mean across out-of-fold validation folds)",
    "test_pr_auc": "sklearn average_precision_score on sealed test (step-wise precision-recall AP)",
    "test_pr_auc_sklearn_average_precision": "sklearn average_precision_score on sealed test (step-wise precision-recall AP)",
    "test_roc_auc": "sklearn roc_auc_score on sealed test",
    "f1/precision/recall/accuracy": "computed from prediction_official at threshold_raw on sealed test",
    "brier": "mean squared error of reported probabilities (raw or Platt-calibrated separately)",
    "expected_cost": "mean(cost_fn * FN + cost_fp * FP) at the operating threshold",
    "predicted_positive_rate": "share of rows flagged as predicted default (risk flag), not credit approval",
    "fairness": (
        "descriptive subgroup disparity metrics; each level reports n (and n_positives) "
        "with Wilson 95% intervals for recall/precision/selection/default rate; small "
        "subgroups have wide uncertainty; not a legal or causal fairness determination"
    ),
    "permutation_importance": "partial-coordinate drop in PR-AUC on a small sample (permutation_importance_std across repeats); not incremental feature-group proof",
    "subgroup_uncertainty": "Wilson score 95% binomial intervals; subgroup size n is reported alongside every rate",
    "bootstrap_ci": (
        "percentile bootstrap over rows; F1/recall/precision resample the official "
        "policy predictions so intervals match the prediction artifact"
    ),
}


def bootstrap_ci(
    y_true: Iterable[float],
    y_prob: Iterable[float],
    threshold: float,
    iters: int = 1000,
    seed: int = 42,
    y_pred: Iterable[float] | None = None,
) -> dict[str, dict[str, float]]:
    """Bootstrap 95% CIs for the headline metrics.

    When y_pred is provided, F1/recall/precision resample the official
    predictions directly so the interval matches the policy artifact.
    """
    y_true = np.asarray(list(y_true), dtype=int)
    y_prob = np.asarray(list(y_prob), dtype=float)
    if len(y_true) != len(y_prob) or len(y_true) == 0:
        raise ValueError("y_true and y_prob must be non-empty and have the same length")
    if not np.isfinite(y_prob).all():
        raise ValueError("y_prob contains non-finite values")
    if y_pred is None:
        predicted_all = y_prob >= float(threshold)
    else:
        candidate = np.asarray(list(y_pred), dtype=int)
        if len(candidate) != len(y_true) or not np.isin(candidate, (0, 1)).all():
            raise ValueError("y_pred must be binary and the same length as y_true")
        predicted_all = candidate.astype(bool)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    records = []
    for _ in range(iters):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if yt.min() == yt.max():
            continue
        predicted = predicted_all[idx]
        records.append(
            {
                "pr_auc": average_precision_score(yt, yp),
                "roc_auc": roc_auc_score(yt, yp),
                "f1": f1_score(yt, predicted, zero_division=0),
                "recall": recall_score(yt, predicted, zero_division=0),
                "precision": precision_score(yt, predicted, zero_division=0),
            }
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("bootstrap produced no valid resamples (degenerate labels)")
    return {
        column: {
            "mean": float(frame[column].mean()),
            "ci_low": float(frame[column].quantile(0.025)),
            "ci_high": float(frame[column].quantile(0.975)),
        }
        for column in frame.columns
    }


# ---------------------------------------------------------------------------
# Calibration / lift
# ---------------------------------------------------------------------------


def calibration_table(y_true: Iterable[float], y_prob: Iterable[float], bins: int = 10) -> pd.DataFrame:
    y_true = np.asarray(list(y_true), dtype=int)
    y_prob = np.asarray(list(y_prob), dtype=float)
    edges = np.quantile(y_prob, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    records = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (y_prob > low) & (y_prob <= high)
        n = int(mask.sum())
        if not n:
            continue
        observed = int(y_true[mask].sum())
        ci_low, ci_high = wilson_ci(observed, n)
        records.append(
            {
                "bin_low": float(low),
                "bin_high": float(high),
                "n": n,
                "mean_predicted": float(y_prob[mask].mean()),
                "observed_rate": observed / n,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return pd.DataFrame.from_records(records)


def fit_platt(y_true: Iterable[float], y_prob: Iterable[float]) -> dict[str, float]:
    """Fit Platt scaling p' = sigmoid(a * logit(p) + b) on validation data."""
    from sklearn.linear_model import LogisticRegression

    y_true = np.asarray(list(y_true), dtype=int)
    if len(np.unique(y_true)) < 2:
        raise ValueError("both classes are required to fit a calibrator")
    p = np.clip(np.asarray(list(y_prob), dtype=float), 1e-7, 1 - 1e-7)
    if not np.isfinite(p).all():
        raise ValueError("y_prob contains non-finite values")
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    model.fit(logits, y_true)
    a = float(model.coef_[0][0])
    b = float(model.intercept_[0])
    if not np.isfinite(a) or not np.isfinite(b) or a <= 0:
        raise ValueError(
            f"Platt calibration must be finite and monotonic (a > 0); got a={a!r}, b={b!r}"
        )
    return {"a": a, "b": b}


def apply_platt(y_prob: Iterable[float], a: float, b: float) -> np.ndarray:
    """Apply Platt scaling to probabilities."""
    p_raw = np.asarray(y_prob, dtype=float)
    if not np.isfinite(p_raw).all():
        raise ValueError("y_prob contains non-finite values")
    if not np.isfinite(float(a)) or not np.isfinite(float(b)):
        raise ValueError("Platt parameters must be finite")
    p = np.clip(p_raw, 1e-7, 1 - 1e-7)
    logits = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-(float(a) * logits + float(b))))


def lift_table(y_true: Iterable[float], y_prob: Iterable[float], bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y_true": np.asarray(list(y_true), dtype=int), "y_prob": np.asarray(list(y_prob), dtype=float)})
    frame["decile"] = pd.qcut(frame["y_prob"].rank(method="first", ascending=False), bins, labels=False) + 1
    prevalence = frame["y_true"].mean()
    grouped = frame.groupby("decile", observed=True)["y_true"].agg(["count", "sum", "mean"]).reset_index()
    grouped.columns = ["decile", "n", "defaults", "default_rate"]
    grouped["lift"] = grouped["default_rate"] / prevalence
    grouped["cumulative_capture"] = grouped["defaults"].cumsum() / grouped["defaults"].sum()
    grouped["mean_score"] = frame.groupby("decile", observed=True)["y_prob"].mean().values
    return grouped


# ---------------------------------------------------------------------------
# Segments / fairness
# ---------------------------------------------------------------------------


def segment_metrics(
    frame: pd.DataFrame,
    segment_col: str,
    threshold: float,
    label_col: str = "Default",
    prob_col: str = "probability_default",
) -> pd.DataFrame:
    records = []
    for level, group in frame.groupby(segment_col, observed=True):
        y_true = group[label_col].to_numpy()
        y_pred = group[prob_col].to_numpy() >= threshold
        tp = int(((y_true == 1) & y_pred).sum())
        fn = int(((y_true == 1) & ~y_pred).sum())
        fp = int(((y_true == 0) & y_pred).sum())
        tn = int(((y_true == 0) & ~y_pred).sum())
        recall_low, recall_high = wilson_ci(tp, tp + fn)
        precision_low, precision_high = wilson_ci(tp, tp + fp)
        selection_low, selection_high = wilson_ci(tp + fp, len(group))
        default_low, default_high = wilson_ci(tp + fn, len(group))
        records.append(
            {
                "segment": segment_col,
                "level": str(level),
                "n": len(group),
                "n_positives": tp + fn,
                "default_rate": float(y_true.mean()),
                "default_rate_ci_low": default_low,
                "default_rate_ci_high": default_high,
                "predicted_positive_rate": float(y_pred.mean()),
                "predicted_positive_ci_low": selection_low,
                "predicted_positive_ci_high": selection_high,
                "precision": _safe_divide(tp, tp + fp),
                "precision_ci_low": precision_low,
                "precision_ci_high": precision_high,
                "recall_tpr": _safe_divide(tp, tp + fn),
                "recall_ci_low": recall_low,
                "recall_ci_high": recall_high,
                "fpr": _safe_divide(fp, fp + tn),
                "mean_probability": float(group[prob_col].mean()),
            }
        )
    return pd.DataFrame.from_records(records)


def fairness_report(
    frame: pd.DataFrame,
    protected_cols: Iterable[str],
    threshold: float,
    label_col: str = "Default",
    prob_col: str = "probability_default",
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for column in protected_cols:
        table = segment_metrics(frame, column, threshold, label_col, prob_col)
        selection = table["predicted_positive_rate"]
        tpr = table["recall_tpr"].dropna()
        report[column] = {
            "levels": table.to_dict(orient="records"),
            "disparate_impact_ratio": float(selection.min() / selection.max()) if selection.max() > 0 else float("nan"),
            "equal_opportunity_gap": float(tpr.max() - tpr.min()) if len(tpr) else float("nan"),
            "passes_80_percent_rule": bool(selection.min() / selection.max() >= 0.8) if selection.max() > 0 else False,
        }
    return report


# ---------------------------------------------------------------------------
# Error profiling
# ---------------------------------------------------------------------------


def error_profile(
    frame: pd.DataFrame,
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    threshold: float,
    label_col: str = "Default",
    prob_col: str = "probability_default",
) -> dict[str, Any]:
    """Describe FP / FN / TP / TN populations (what the model gets wrong, and where)."""
    frame = frame.copy()
    predicted = frame[prob_col] >= threshold
    actual = frame[label_col] == 1
    frame["outcome"] = np.select(
        [predicted & actual, predicted & ~actual, ~predicted & actual],
        ["TP", "FP", "FN"],
        default="TN",
    )
    counts = frame["outcome"].value_counts().to_dict()

    numeric_records = []
    for column in numeric_cols:
        overall_std = frame[column].std(ddof=0)
        if not overall_std:
            continue
        means = frame.groupby("outcome", observed=True)[column].mean()
        record = {"feature": column, "overall_mean": float(frame[column].mean())}
        for outcome in ("FP", "FN", "TP", "TN"):
            record[f"mean_{outcome}"] = float(means.get(outcome, np.nan))
            record[f"smd_{outcome}_vs_TN"] = float((means.get(outcome, np.nan) - means.get("TN", np.nan)) / overall_std)
        numeric_records.append(record)
    numeric_table = pd.DataFrame.from_records(numeric_records).sort_values(
        "smd_FN_vs_TN", key=lambda s: s.abs(), ascending=False
    )

    categorical_records = []
    for column in categorical_cols:
        for level, group in frame.groupby(column, observed=True):
            categorical_records.append(
                {
                    "feature": column,
                    "level": str(level),
                    "n": len(group),
                    "default_rate": float(group[label_col].mean()),
                    "share_of_FP": float((group["outcome"] == "FP").mean()),
                    "share_of_FN": float((group["outcome"] == "FN").mean()),
                }
            )
    categorical_table = pd.DataFrame.from_records(categorical_records)
    return {
        "outcome_counts": {key: int(value) for key, value in counts.items()},
        "numeric": numeric_table,
        "categorical": categorical_table,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _save(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_pr_curve(y_true, y_prob, threshold: float, path: Path) -> str:
    y_true = np.asarray(list(y_true), dtype=int)
    y_prob = np.asarray(list(y_prob), dtype=float)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    base = y_true.mean()
    predicted = y_prob >= threshold
    point_p = _safe_divide(((y_true == 1) & predicted).sum(), predicted.sum())
    point_r = _safe_divide(((y_true == 1) & predicted).sum(), (y_true == 1).sum())

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#C44E52", label=f"PR curve (AP = {ap:.4f})")
    ax.axhline(base, color="gray", linestyle="--", linewidth=1, label=f"baseline ({base:.3f})")
    ax.scatter([point_r], [point_p], color="black", zorder=5, label=f"threshold {threshold:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve (test)")
    ax.legend()
    return _save(fig, path)


def plot_roc_curve(y_true, y_prob, path: Path) -> str:
    y_true = np.asarray(list(y_true), dtype=int)
    y_prob = np.asarray(list(y_prob), dtype=float)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#4C72B0", label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (test)")
    ax.legend()
    return _save(fig, path)


def plot_calibration(table: pd.DataFrame, path: Path, calibrated: pd.DataFrame | None = None) -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="perfect")
    ax.errorbar(
        table["mean_predicted"],
        table["observed_rate"],
        yerr=[table["observed_rate"] - table["ci_low"], table["ci_high"] - table["observed_rate"]],
        marker="o",
        capsize=3,
        color="#55A868",
        label="raw",
    )
    if calibrated is not None:
        ax.plot(calibrated["mean_predicted"], calibrated["observed_rate"], marker="s", color="#C44E52", label="Platt-calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Reliability diagram (test)")
    ax.legend()
    return _save(fig, path)


def plot_confusion(metrics: dict[str, Any], path: Path) -> str:
    cm = metrics["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["true 0", "true 1"])
    ax.set_title(f"Confusion matrix @ {metrics['threshold']:.4f}")
    fig.colorbar(im, ax=ax)
    return _save(fig, path)


def plot_score_distribution(frame: pd.DataFrame, threshold: float, path: Path, prob_col="probability_default", label_col="Default") -> str:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, 1, 41)
    ax.hist(frame.loc[frame[label_col] == 0, prob_col], bins=bins, alpha=0.6, label="non-default", color="#4C72B0")
    ax.hist(frame.loc[frame[label_col] == 1, prob_col], bins=bins, alpha=0.6, label="default", color="#C44E52")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1, label=f"threshold {threshold:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel("P(default)")
    ax.set_ylabel("Loans (log)")
    ax.set_title("Predicted probability distribution by class (test)")
    ax.legend()
    return _save(fig, path)


def plot_segment_recall(segments: pd.DataFrame, path: Path) -> str:
    groups = list(segments.groupby("segment", observed=True))
    ncols = min(len(groups), 3)
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows), squeeze=False)
    for ax, (column, group) in zip(axes.flat, groups):
        ordered = group.sort_values("recall_tpr")
        ax.barh(ordered["level"], ordered["recall_tpr"], color="#C44E52", alpha=0.85)
        ax.set_xlim(0, 1)
        ax.set_title(f"Recall by {column}")
        ax.set_xlabel("TPR")
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_permutation_importance(table: pd.DataFrame, path: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = table.sort_values("importance_mean")
    ax.barh(data["feature"], data["importance_mean"], xerr=data["importance_std"], color="#8172B2", capsize=3)
    ax.set_xlabel("PR-AUC drop when permuted")
    ax.set_title("Permutation importance (validation sample)")
    return _save(fig, path)


def save_json(payload: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return str(path)
