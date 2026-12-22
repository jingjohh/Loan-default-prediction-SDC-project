"""Training, model selection and final evaluation.

Flow
----
1. Balanced class weights on the training split.
2. Cross-validated comparison of the four-model zoo (base grids), then an
   extended grid for the top-k models; all results are persisted.
3. Champion chosen by mean CV PR-AUC.
4. Positive-class weight multiplier swept on the validation split.
5. Operating threshold chosen on validation (max F1 with a recall floor).
6. Final refit on train + validation.
7. One-shot evaluation on the sealed test split (metrics, CIs, calibration,
   segments, fairness, error profile, permutation importance).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import array_to_vector, vector_to_array
from pyspark.ml.tuning import CrossValidator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import evaluation
from .config import AppConfig, ensure_output_dirs
from .feature_adapter import FeatureInputs, build_team_stages, load_feature_inputs
from .models import build_param_grid, build_pipeline, model_zoo, set_classifier_params
from .splitting import load_splits


# ---------------------------------------------------------------------------
# Weights and metrics helpers
# ---------------------------------------------------------------------------


def add_class_weight(
    df: DataFrame, label_col: str, positive_multiplier: float = 1.0
) -> tuple[DataFrame, dict[str, Any]]:
    """Attach balanced class weights (optionally up-weighting the positive class)."""
    counts = {float(row[label_col]): int(row["count"]) for row in df.groupBy(label_col).count().collect()}
    if 0.0 not in counts or 1.0 not in counts:
        raise ValueError(f"both classes are required, found {sorted(counts)}")
    total = sum(counts.values())
    weight_positive = total / (2 * counts[1.0]) * positive_multiplier
    weight_negative = total / (2 * counts[0.0])
    weighted = df.withColumn(
        "class_weight",
        F.when(F.col(label_col) == 1.0, F.lit(weight_positive)).otherwise(F.lit(weight_negative)),
    )
    stats = {
        "counts": {str(key): value for key, value in counts.items()},
        "weight_positive": weight_positive,
        "weight_negative": weight_negative,
        "positive_multiplier": positive_multiplier,
    }
    return weighted, stats


def _evaluator(cfg: AppConfig, metric: str = "areaUnderPR") -> BinaryClassificationEvaluator:
    return BinaryClassificationEvaluator(
        labelCol=cfg.data.label_col, rawPredictionCol="rawPrediction", metricName=metric
    )


def _collect_predictions(predictions: DataFrame, cfg: AppConfig, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Collect id, label, probability and any extra columns to the driver."""
    columns = [cfg.data.id_col, cfg.data.label_col]
    for column in extra_cols or []:
        if column in predictions.columns and column not in columns:
            columns.append(column)
    pdf = (
        predictions.withColumn("probability_default", vector_to_array(F.col("probability"))[1])
        .select(*columns, "probability_default", "prediction")
        .toPandas()
    )
    pdf[cfg.data.label_col] = pdf[cfg.data.label_col].astype(int)
    return pdf


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------


def run_cv(
    pipeline: Pipeline,
    grid: list[dict],
    train_df: DataFrame,
    cfg: AppConfig,
    model_key: str,
    stage: str,
) -> dict[str, Any]:
    cross_validator = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=grid,
        evaluator=_evaluator(cfg),
        numFolds=cfg.modeling.cv_folds,
        seed=cfg.seed,
        parallelism=cfg.modeling.cv_parallelism,
    )
    start = time.time()
    cv_model = cross_validator.fit(train_df)
    seconds = time.time() - start
    scored = sorted(zip(grid, cv_model.avgMetrics), key=lambda pair: pair[1], reverse=True)
    rows = [
        {
            "model": model_key,
            "stage": stage,
            "rank": rank,
            "pr_auc": float(metric),
            "params": json.dumps({param.name: value for param, value in params.items()}, default=str),
            "cv_seconds": round(seconds, 1),
        }
        for rank, (params, metric) in enumerate(scored, start=1)
    ]
    best_params, best_metric = scored[0]
    return {
        "rows": rows,
        "best_params": {param.name: value for param, value in best_params.items()},
        "best_pr_auc": float(best_metric),
        "seconds": seconds,
    }


def run_model_comparison(
    cfg: AppConfig,
    inputs: FeatureInputs,
    train_df: DataFrame,
    external_stages: list | None = None,
    log=print,
) -> dict[str, Any]:
    """Compare the zoo with CV, tune the top-k models, write the champion file."""
    zoo = model_zoo(cfg.seed)
    results_path = cfg.paths.metrics_dir / "cv_results.csv"
    cfg.paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    best_by_model: dict[str, dict[str, Any]] = {}

    for key, spec in zoo.items():
        pipeline = build_pipeline(
            spec,
            inputs.numeric_cols,
            inputs.categorical_cols,
            cfg.data.label_col,
            weight_col="class_weight",
            vector_col=inputs.vector_col,
            external_stages=external_stages,
        )
        grid = build_param_grid(pipeline, spec.base_grid)
        log(f"[cv] {key} ({spec.display_name}) base: {len(grid)} configs x {cfg.modeling.cv_folds} folds")
        outcome = run_cv(pipeline, grid, train_df, cfg, key, "base")
        best_by_model[key] = {"display_name": spec.display_name, "stage": "base", **{k: v for k, v in outcome.items() if k != "rows"}}
        all_rows.extend(outcome["rows"])
        pd.DataFrame(all_rows).to_csv(results_path, index=False)
        log(f"[cv] {key} base best PR-AUC={outcome['best_pr_auc']:.4f} ({outcome['seconds']:.0f}s)")

    top_keys = sorted(best_by_model, key=lambda k: best_by_model[k]["best_pr_auc"], reverse=True)[
        : cfg.modeling.top_k_models
    ]
    log(f"[cv] extended tuning for: {top_keys}")

    for key in top_keys:
        spec = zoo[key]
        pipeline = build_pipeline(
            spec,
            inputs.numeric_cols,
            inputs.categorical_cols,
            cfg.data.label_col,
            weight_col="class_weight",
            vector_col=inputs.vector_col,
            external_stages=external_stages,
        )
        grid = build_param_grid(pipeline, spec.extended_grid)
        log(f"[cv] {key} extended: {len(grid)} configs x {cfg.modeling.cv_folds} folds")
        outcome = run_cv(pipeline, grid, train_df, cfg, key, "extended")
        all_rows.extend(outcome["rows"])
        pd.DataFrame(all_rows).to_csv(results_path, index=False)
        if outcome["best_pr_auc"] > best_by_model[key]["best_pr_auc"]:
            best_by_model[key] = {
                "display_name": spec.display_name,
                "stage": "extended",
                **{k: v for k, v in outcome.items() if k != "rows"},
            }
        log(f"[cv] {key} extended best PR-AUC={outcome['best_pr_auc']:.4f} ({outcome['seconds']:.0f}s)")

    champion_key = max(best_by_model, key=lambda k: best_by_model[k]["best_pr_auc"])
    champion = {
        "model": champion_key,
        "display_name": best_by_model[champion_key]["display_name"],
        "stage": best_by_model[champion_key]["stage"],
        "cv_pr_auc": best_by_model[champion_key]["best_pr_auc"],
        "params": best_by_model[champion_key]["best_params"],
        "seed": cfg.seed,
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "ranking": [
            {"model": key, "cv_pr_auc": value["best_pr_auc"], "stage": value["stage"]}
            for key, value in sorted(best_by_model.items(), key=lambda kv: kv[1]["best_pr_auc"], reverse=True)
        ],
    }
    (cfg.paths.metrics_dir / "champion.json").write_text(json.dumps(champion, indent=2, default=str), encoding="utf-8")
    log(f"[cv] champion: {champion_key} ({champion['display_name']}) PR-AUC={champion['cv_pr_auc']:.4f}")
    return champion


# ---------------------------------------------------------------------------
# Champion-specific stages
# ---------------------------------------------------------------------------


def select_weight_multiplier(
    cfg: AppConfig,
    inputs: FeatureInputs,
    champion: dict[str, Any],
    train_df: DataFrame,
    validation_df: DataFrame,
    external_stages: list | None = None,
    log=print,
) -> dict[str, Any]:
    """Sweep the positive-class weight multiplier on the validation split."""
    spec = model_zoo(cfg.seed)[champion["model"]]
    records, best = [], None
    for multiplier in cfg.modeling.positive_weight_multipliers:
        weighted, stats = add_class_weight(train_df, cfg.data.label_col, multiplier)
        pipeline = build_pipeline(
            spec,
            inputs.numeric_cols,
            inputs.categorical_cols,
            cfg.data.label_col,
            weight_col="class_weight",
            vector_col=inputs.vector_col,
            external_stages=external_stages,
        )
        set_classifier_params(pipeline, champion["params"])
        model = pipeline.fit(weighted)
        predictions = model.transform(validation_df)
        pr_auc = _evaluator(cfg).evaluate(predictions)
        roc_auc = _evaluator(cfg, "areaUnderROC").evaluate(predictions)
        records.append({"multiplier": multiplier, "val_pr_auc": pr_auc, "val_roc_auc": roc_auc, "weights": stats})
        log(f"[weight] multiplier={multiplier}: val PR-AUC={pr_auc:.4f} ROC-AUC={roc_auc:.4f}")
        if best is None or pr_auc > best["val_pr_auc"]:
            best = {"multiplier": multiplier, "val_pr_auc": pr_auc, "val_roc_auc": roc_auc, "model": model}
    pd.DataFrame(
        [{k: v for k, v in record.items() if k != "weights"} for record in records]
    ).to_csv(cfg.paths.metrics_dir / "weight_sweep.csv", index=False)
    assert best is not None
    return best


def tune_threshold(
    cfg: AppConfig, model, validation_df: DataFrame
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float]]:
    pdf = _collect_predictions(model.transform(validation_df), cfg)
    info = evaluation.choose_thresholds(
        pdf[cfg.data.label_col],
        pdf["probability_default"],
        recall_floor=cfg.modeling.recall_floor,
        cost_fn=cfg.modeling.cost_fn,
        cost_fp=cfg.modeling.cost_fp,
    )
    evaluation.save_json(info, cfg.paths.metrics_dir / "thresholds.json")
    validation_metrics = evaluation.metric_suite(
        pdf[cfg.data.label_col], pdf["probability_default"], info["primary_threshold"], cfg.modeling.cost_fn, cfg.modeling.cost_fp
    )
    evaluation.save_json(validation_metrics, cfg.paths.metrics_dir / "validation_metrics.json")

    platt = evaluation.fit_platt(pdf[cfg.data.label_col], pdf["probability_default"])
    threshold_calibrated = float(
        evaluation.apply_platt([info["primary_threshold"]], platt["a"], platt["b"])[0]
    )
    evaluation.save_json(
        {**platt, "threshold_raw": info["primary_threshold"], "threshold_calibrated": threshold_calibrated},
        cfg.paths.metrics_dir / "platt_calibration.json",
    )
    return info, pdf, platt


def fit_final_model(
    cfg: AppConfig,
    inputs: FeatureInputs,
    champion: dict[str, Any],
    multiplier: float,
    train_df: DataFrame,
    validation_df: DataFrame,
    external_stages: list | None = None,
) -> tuple[PipelineModel, dict[str, Any]]:
    spec = model_zoo(cfg.seed)[champion["model"]]
    pipeline = build_pipeline(
        spec,
        inputs.numeric_cols,
        inputs.categorical_cols,
        cfg.data.label_col,
        weight_col="class_weight",
        vector_col=inputs.vector_col,
        external_stages=external_stages,
    )
    set_classifier_params(pipeline, champion["params"])
    combined = train_df.unionByName(validation_df)
    weighted, weight_stats = add_class_weight(combined, cfg.data.label_col, multiplier)
    model = pipeline.fit(weighted)
    model_path = cfg.paths.models_dir / "loan_default_pipeline"
    model.write().overwrite().save(str(model_path))
    metadata = {
        "champion": champion,
        "multiplier": multiplier,
        "weights": weight_stats,
        "trained_on_rows": combined.count(),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "path": str(model_path),
    }
    (cfg.paths.models_dir / "final_model_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    return model, metadata


# ---------------------------------------------------------------------------
# Permutation importance
# ---------------------------------------------------------------------------


def permutation_importance(
    classifier,
    assembled: DataFrame,
    cfg: AppConfig,
    feature_indices: list[tuple[int, str]],
    repeats: int = 2,
) -> pd.DataFrame:
    """PR-AUC drop after shuffling one assembled-vector coordinate at a time.

    The assembled features are collected to the driver (bounded sample), each
    coordinate is permuted in numpy, and the rows are scored by the fitted
    classifier - no join trickery that could silently restore the original order.
    """
    evaluator = _evaluator(cfg)
    sample = (
        assembled.orderBy(F.rand(cfg.seed))
        .limit(cfg.modeling.permutation_sample)
        .select(cfg.data.label_col, vector_to_array(F.col("features")).alias("_arr"))
        .toPandas()
    )
    matrix = np.vstack(sample["_arr"].to_numpy()).astype(np.float64)
    labels = sample[cfg.data.label_col].to_numpy()
    spark = assembled.sparkSession

    def score(candidate: np.ndarray) -> float:
        frame = pd.DataFrame({"_arr": candidate.tolist(), cfg.data.label_col: labels})
        scored = classifier.transform(
            spark.createDataFrame(frame).withColumn("features", array_to_vector(F.col("_arr")))
        )
        return float(evaluator.evaluate(scored))

    base = score(matrix)
    records = []
    for index, name in feature_indices:
        drops = []
        for repeat in range(repeats):
            rng = np.random.default_rng(cfg.seed + 101 * repeat + index)
            permuted = matrix.copy()
            permuted[:, index] = rng.permutation(permuted[:, index])
            drops.append(base - score(permuted))
        records.append(
            {"feature": name, "importance_mean": float(np.mean(drops)), "importance_std": float(np.std(drops))}
        )
    return pd.DataFrame.from_records(records).sort_values("importance_mean", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Holdout evaluation
# ---------------------------------------------------------------------------


def evaluate_holdout(
    cfg: AppConfig,
    inputs: FeatureInputs,
    model: PipelineModel,
    test_df: DataFrame,
    threshold_info: dict[str, Any],
    platt: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate the final model once on the sealed test split and persist everything."""
    metrics_dir = cfg.paths.metrics_dir
    figures_dir = cfg.paths.figures_dir
    predictions_dir = cfg.paths.outputs_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    predictions = model.transform(test_df)
    protected = ["Education", "EmploymentType", "MaritalStatus", "LoanPurpose", "HasCoSigner"]
    pdf = _collect_predictions(
        predictions,
        cfg,
        extra_cols=protected + list(inputs.numeric_cols) + list(inputs.categorical_cols),
    )
    pdf.to_parquet(predictions_dir / "test_predictions.parquet", index=False)

    threshold = threshold_info["primary_threshold"]
    y_true, y_prob = pdf[cfg.data.label_col], pdf["probability_default"]

    metrics = evaluation.metric_suite(y_true, y_prob, threshold, cfg.modeling.cost_fn, cfg.modeling.cost_fp)
    confidence = evaluation.bootstrap_ci(
        y_true, y_prob, threshold, iters=cfg.modeling.bootstrap_iters, seed=cfg.seed
    )

    calibrated_probability = evaluation.apply_platt(y_prob, platt["a"], platt["b"]) if platt else y_prob
    threshold_calibrated = (
        float(evaluation.apply_platt([threshold], platt["a"], platt["b"])[0]) if platt else threshold
    )
    calibrated_metrics = evaluation.metric_suite(
        y_true, calibrated_probability, threshold_calibrated, cfg.modeling.cost_fn, cfg.modeling.cost_fp
    )

    calibration = evaluation.calibration_table(y_true, y_prob, cfg.modeling.calibration_bins)
    calibration.to_csv(metrics_dir / "calibration.csv", index=False)
    calibrated_table = evaluation.calibration_table(
        y_true, calibrated_probability, cfg.modeling.calibration_bins
    )
    calibrated_table.to_csv(metrics_dir / "calibration_platt.csv", index=False)
    lift = evaluation.lift_table(y_true, y_prob)
    lift.to_csv(metrics_dir / "lift.csv", index=False)

    segments = pd.concat(
        [
            evaluation.segment_metrics(pdf, column, threshold, cfg.data.label_col, "probability_default")
            for column in protected
        ],
        ignore_index=True,
    )
    segments.to_csv(metrics_dir / "segment_metrics.csv", index=False)
    fairness = evaluation.fairness_report(pdf, protected, threshold, cfg.data.label_col, "probability_default")

    errors = evaluation.error_profile(
        pdf,
        list(inputs.numeric_cols),
        list(inputs.categorical_cols),
        threshold,
        cfg.data.label_col,
        "probability_default",
    )
    errors["numeric"].to_csv(metrics_dir / "error_profile_numeric.csv", index=False)
    errors["categorical"].to_csv(metrics_dir / "error_profile_categorical.csv", index=False)

    # Permutation importance on a validation-sized sample of the assembled test features.
    preprocessing = PipelineModel(stages=model.stages[:-1])
    classifier = model.stages[-1]
    assembled = preprocessing.transform(test_df)
    if hasattr(classifier, "featureImportances"):
        importance_vector = classifier.featureImportances.toArray()
    elif hasattr(classifier, "coefficients"):
        importance_vector = np.abs(classifier.coefficients.toArray())
    else:
        importance_vector = np.ones(len(inputs.numeric_cols))
    numeric_count = len(inputs.numeric_cols)
    top_indices = np.argsort(-importance_vector[:numeric_count])[:6]
    feature_indices = [(int(i), inputs.numeric_cols[int(i)]) for i in sorted(top_indices)]
    importance = permutation_importance(
        classifier,
        assembled,
        cfg,
        feature_indices,
        repeats=max(1, cfg.modeling.permutation_repeats - 1),
    )
    importance.to_csv(metrics_dir / "permutation_importance.csv", index=False)

    figure_paths = {
        "pr_curve": evaluation.plot_pr_curve(y_true, y_prob, threshold, figures_dir / "eval_pr_curve.png"),
        "roc_curve": evaluation.plot_roc_curve(y_true, y_prob, figures_dir / "eval_roc_curve.png"),
        "calibration": evaluation.plot_calibration(
            calibration, figures_dir / "eval_calibration.png", calibrated=calibrated_table
        ),
        "confusion": evaluation.plot_confusion(metrics, figures_dir / "eval_confusion_matrix.png"),
        "score_distribution": evaluation.plot_score_distribution(
            pdf, threshold, figures_dir / "eval_score_distribution.png"
        ),
        "segment_recall": evaluation.plot_segment_recall(segments, figures_dir / "eval_segment_recall.png"),
        "permutation_importance": evaluation.plot_permutation_importance(
            importance, figures_dir / "eval_permutation_importance.png"
        ),
    }

    payload = {
        "metrics": metrics,
        "bootstrap_95ci": confidence,
        "threshold_policy": threshold_info,
        "fairness": fairness,
        "error_outcome_counts": errors["outcome_counts"],
        "calibration_platt": {
            "platt": platt,
            "threshold_raw": threshold,
            "threshold_calibrated": threshold_calibrated,
            "brier_raw": metrics["brier"],
            "brier_calibrated": calibrated_metrics["brier"],
            "log_loss_raw": metrics["log_loss"],
            "log_loss_calibrated": calibrated_metrics["log_loss"],
            "pr_auc_calibrated": calibrated_metrics["pr_auc"],
            "roc_auc_calibrated": calibrated_metrics["roc_auc"],
        },
        "figures": figure_paths,
    }
    evaluation.save_json(payload, metrics_dir / "test_metrics.json")
    return payload


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _feature_inputs_for_modeling(cfg: AppConfig, spark, splits: dict[str, DataFrame]) -> FeatureInputs:
    """Rebuild the feature metadata from the split summary (fallback: read data)."""
    summary_path = cfg.paths.processed_dir / "splits" / "split_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        feature_meta = summary.get("features")
        if feature_meta:
            return FeatureInputs(
                df=splits["train"],
                id_col=cfg.data.id_col,
                label_col=cfg.data.label_col,
                numeric_cols=tuple(feature_meta["numeric_cols"]),
                categorical_cols=tuple(feature_meta["categorical_cols"]),
                source=feature_meta["source"],
                vector_col=feature_meta.get("vector_col"),
            )
    return load_feature_inputs(spark, cfg, df=splits["train"])


def run_modeling(cfg: AppConfig, spark, reuse_cv: bool = False, log=print) -> dict[str, Any]:
    """End-to-end modeling stage: compare -> select -> threshold -> refit -> evaluate."""
    ensure_output_dirs(cfg)
    splits = load_splits(cfg, spark)
    inputs = _feature_inputs_for_modeling(cfg, spark, splits)
    train_df = splits["train"].cache()

    external_stages = None
    team_metadata: dict[str, object] = {}
    if inputs.source == "team_pipeline":
        external_stages, team_metadata = build_team_stages(cfg, train_df)
        (cfg.paths.metrics_dir / "team_feature_metadata.json").write_text(
            json.dumps(team_metadata, indent=2, default=str), encoding="utf-8"
        )
        log(
            f"[features] merged Task-2 pipeline: {len(external_stages)} stages, "
            f"low-income threshold={team_metadata['low_income_threshold']:.2f}"
        )

    weighted_train, _ = add_class_weight(train_df, cfg.data.label_col, 1.0)
    champion_path = cfg.paths.metrics_dir / "champion.json"
    if reuse_cv and champion_path.exists():
        champion = json.loads(champion_path.read_text(encoding="utf-8"))
        log(f"[cv] reusing champion from {champion_path}: {champion['model']}")
    else:
        champion = run_model_comparison(
            cfg, inputs, weighted_train, external_stages=external_stages, log=log
        )

    best_weight = select_weight_multiplier(
        cfg, inputs, champion, train_df, splits["validation"], external_stages=external_stages, log=log
    )
    threshold_info, _, platt = tune_threshold(cfg, best_weight["model"], splits["validation"])
    log(f"[threshold] primary={threshold_info['primary_threshold']:.4f} ({threshold_info['primary_policy']})")

    final_model, metadata = fit_final_model(
        cfg,
        inputs,
        champion,
        best_weight["multiplier"],
        train_df,
        splits["validation"],
        external_stages=external_stages,
    )
    payload = evaluate_holdout(cfg, inputs, final_model, splits["test"], threshold_info, platt)
    train_df.unpersist()

    summary = {
        "champion": champion["model"],
        "champion_display_name": champion["display_name"],
        "cv_pr_auc": champion["cv_pr_auc"],
        "weight_multiplier": best_weight["multiplier"],
        "validation_pr_auc_at_multiplier": best_weight["val_pr_auc"],
        "threshold": threshold_info["primary_threshold"],
        "feature_source": inputs.source,
        "team_features": team_metadata,
        "test_pr_auc": payload["metrics"]["pr_auc"],
        "test_roc_auc": payload["metrics"]["roc_auc"],
        "test_f1": payload["metrics"]["f1"],
        "test_recall": payload["metrics"]["recall"],
        "test_precision": payload["metrics"]["precision"],
        "model_path": metadata["path"],
    }
    evaluation.save_json(summary, cfg.paths.metrics_dir / "modeling_summary.json")
    log(f"[done] test PR-AUC={summary['test_pr_auc']:.4f} ROC-AUC={summary['test_roc_auc']:.4f} F1={summary['test_f1']:.4f}")
    return summary
