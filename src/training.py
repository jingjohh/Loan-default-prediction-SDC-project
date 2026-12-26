"""Training, model selection and final evaluation.

Flow (post-hotfix)
------------------
1. Deterministic stratified K-fold assignment on the outer Train split.
2. Fold-local pipeline: for each fold, the Task-2 low-income threshold,
   preprocessing (SQL features + Imputer + Scaler + OHE + Assembler) and
   balanced class weights are fitted on Train \\ fold_k only, then shared by
   every model/config evaluated on that fold. Base grids for the model zoo are
   compared first; the top-k models get the extended grid.
3. Champion chosen by mean out-of-fold Spark areaUnderPR, with a CV fingerprint
   stored in champion.json (required for --reuse-cv).
4. Positive-class weight multiplier swept on Validation using the champion
   architecture fitted on Train only; threshold + Platt calibration chosen on
   Validation predictions of that same Model A.
5. Model A is frozen (no Train+Validation refit) and saved with its metadata.
6. One-shot evaluation on the sealed Test split: official predictions come
   from the centralized decision policy, the Parquet artifact stores raw and
   calibrated probabilities, and every metric is computed from those exact
   official predictions.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import array_to_vector, vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import decision_policy, evaluation
from .artifact_bundle import (
    MANIFEST_FILE,
    POLICY_FILE,
    SCHEMA_VERSION,
    clean_content_sha256,
    config_sha256,
    cv_fingerprint,
    git_commit,
    load_manifest,
    policy_body_sha256,
    runtime_versions,
    sha256_json,
    split_summary_sha256,
    verify_cv_fingerprint,
    write_json,
    write_manifest,
    write_policy,
)
from .cleaning import normalization_rules
from .config import AppConfig, ensure_output_dirs
from .cv import assign_stratified_folds, fold_frames
from .feature_adapter import (
    FeatureInputs,
    build_team_stages,
    load_feature_inputs,
    resolved_feature_metadata,
)
from .features import ENGINEERED_COLS, build_full_stages, compute_low_income_threshold
from .models import build_pipeline, build_preprocessing, model_zoo, set_classifier_params
from .schema import NUMERIC_COLS
from .splitting import load_splits

FOLD_COL = "_cv_fold"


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


def _collect_predictions(
    predictions: DataFrame, cfg: AppConfig, extra_cols: list[str] | None = None
) -> pd.DataFrame:
    """Collect id, label, raw probability and diagnostics to the driver."""
    columns = [cfg.data.id_col, cfg.data.label_col]
    for column in extra_cols or []:
        if column in predictions.columns and column not in columns:
            columns.append(column)
    pdf = (
        predictions.withColumn("probability_raw", vector_to_array(F.col("probability"))[1])
        .withColumn("prediction_spark_default", F.col("prediction").cast("int"))
        .select(*columns, "probability_raw", "prediction_spark_default")
        .toPandas()
    )
    pdf[cfg.data.label_col] = pdf[cfg.data.label_col].astype(int)
    return pdf


def _expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Deterministic cartesian product of a Spark param grid definition."""
    if not grid:
        return [{}]
    names = list(grid)
    return [
        dict(zip(names, values))
        for values in itertools.product(*(grid[name] for name in names))
    ]


def _params_json(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Fold-local cross-validation (MAJOR-01 / MINOR-06)
# ---------------------------------------------------------------------------


def _preprocessing_key(inputs: FeatureInputs, spec) -> str:
    if inputs.source == "team_pipeline":
        return "team_pipeline"
    if inputs.vector_col:
        return "preassembled_vector"
    return f"preprocess_scaling={bool(spec.needs_scaling)}"


def _fit_fold_preprocessor(
    cfg: AppConfig,
    inputs: FeatureInputs,
    fold_train: DataFrame,
    key: str,
    spec,
) -> tuple[PipelineModel | None, dict[str, Any]]:
    """Fit preprocessing on fold_train only; nothing from fold_validation."""
    if key == "team_pipeline":
        threshold = compute_low_income_threshold(fold_train, quantile=cfg.features.low_income_quantile)
        stages = build_full_stages(threshold)
        preprocessor = Pipeline(stages=stages).fit(fold_train)
        return preprocessor, {
            "preprocessor": "team_pipeline",
            "low_income_threshold": threshold,
            "low_income_quantile": cfg.features.low_income_quantile,
            "engineered_cols": list(ENGINEERED_COLS),
        }
    if key == "preassembled_vector":
        return None, {"preprocessor": "preassembled_vector"}
    stages = build_preprocessing(inputs.numeric_cols, inputs.categorical_cols, spec.needs_scaling)
    preprocessor = Pipeline(stages=stages).fit(fold_train)
    return preprocessor, {
        "preprocessor": key,
        "numeric_cols": list(inputs.numeric_cols),
        "categorical_cols": list(inputs.categorical_cols),
        "needs_scaling": bool(spec.needs_scaling),
    }


def _make_classifier(spec, inputs: FeatureInputs, cfg: AppConfig, params: dict[str, Any]):
    classifier = spec.factory()
    classifier.setLabelCol(cfg.data.label_col)
    classifier.setFeaturesCol(inputs.vector_col or "features")
    classifier.setWeightCol("class_weight")
    for name, value in params.items():
        classifier.set(classifier.getParam(name), value)
    return classifier


def _run_stage_folds(
    cfg: AppConfig,
    inputs: FeatureInputs,
    train_df: DataFrame,
    fold_ids: list[int],
    jobs: list[dict[str, Any]],
    stage: str,
    log=print,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate every (model, config) job across all folds, fold-outer.

    Preprocessing is fitted once per (fold, preprocessing key) and shared by
    every config/model that uses the same key on that fold.
    """
    fold_metric_records: list[dict[str, Any]] = []
    fold_metadata: list[dict[str, Any]] = []
    for fold, fold_train, fold_valid in fold_frames(train_df, fold_ids, FOLD_COL):
        fold_start = time.time()
        prepared: dict[str, tuple[DataFrame, DataFrame, dict[str, Any]]] = {}
        try:
            for job in jobs:
                spec = job["spec"]
                key = _preprocessing_key(inputs, spec)
                if key not in prepared:
                    preprocessor, meta = _fit_fold_preprocessor(cfg, inputs, fold_train, key, spec)
                    if preprocessor is None:
                        raw_train, raw_valid = fold_train, fold_valid
                    else:
                        raw_train = preprocessor.transform(fold_train)
                        raw_valid = preprocessor.transform(fold_valid)
                    weighted_train, weight_stats = add_class_weight(raw_train, cfg.data.label_col, 1.0)
                    weighted_train = weighted_train.cache()
                    raw_valid = raw_valid.cache()
                    meta = {
                        **meta,
                        "weights": weight_stats,
                        "fold_train_rows": int(weighted_train.count()),
                        "fold_validation_rows": int(raw_valid.count()),
                    }
                    prepared[key] = (weighted_train, raw_valid, meta)
                weighted_train, prepared_valid, meta = prepared[key]
                for config in job["configs"]:
                    classifier = _make_classifier(spec, inputs, cfg, config)
                    start = time.time()
                    fitted = Pipeline(stages=[classifier]).fit(weighted_train)
                    seconds = time.time() - start
                    pr_auc = float(_evaluator(cfg).evaluate(fitted.transform(prepared_valid)))
                    fold_metric_records.append(
                        {
                            "model": job["model"],
                            "stage": stage,
                            "fold": int(fold),
                            "params": _params_json(config),
                            "pr_auc": pr_auc,
                            "fit_seconds": round(seconds, 3),
                        }
                    )
            if prepared:
                first_meta = next(iter(prepared.values()))[2]
                fold_metadata.append(
                    {
                        "fold": int(fold),
                        "stage": stage,
                        "fold_train_rows": first_meta["fold_train_rows"],
                        "fold_validation_rows": first_meta["fold_validation_rows"],
                        "preprocessors": {
                            key: {k: v for k, v in meta.items() if k not in ("fold_train_rows", "fold_validation_rows")}
                            for key, (_, _, meta) in prepared.items()
                        },
                        "fold_seconds": round(time.time() - fold_start, 2),
                    }
                )
        finally:
            for weighted_train, prepared_valid, _ in prepared.values():
                weighted_train.unpersist()
                prepared_valid.unpersist()
        log(
            f"[cv] stage={stage} fold={fold} rows={fold_train.count()}/{fold_valid.count()} "
            f"done in {time.time() - fold_start:.0f}s"
        )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in fold_metric_records:
        grouped.setdefault((record["model"], record["params"]), []).append(record)
    rows: list[dict[str, Any]] = []
    model_seconds: dict[str, float] = {}
    # Rank configs inside each model by mean PR-AUC, then merge models below.
    for (model_key, params_json), records in grouped.items():
        scores = [record["pr_auc"] for record in records]
        fit_seconds = float(sum(record["fit_seconds"] for record in records))
        model_seconds[model_key] = model_seconds.get(model_key, 0.0) + fit_seconds
        rows.append(
            {
                "model": model_key,
                "stage": stage,
                "pr_auc": float(np.mean(scores)),
                "pr_auc_std": float(np.std(scores)),
                "n_folds": len(scores),
                "params": params_json,
                "cv_seconds": round(fit_seconds, 2),
            }
        )
    rows.sort(key=lambda row: (row["model"], -row["pr_auc"], row["params"]))
    return rows, fold_metric_records, fold_metadata


def run_model_comparison(
    cfg: AppConfig,
    inputs: FeatureInputs,
    train_df: DataFrame,
    external_stages: list | None = None,
    log=print,
) -> dict[str, Any]:
    """Compare the zoo with fold-local CV, tune top-k models, write champion.json."""
    zoo = model_zoo(cfg.seed)
    results_path = cfg.paths.metrics_dir / "cv_results.csv"
    fold_results_path = cfg.paths.metrics_dir / "cv_fold_results.csv"
    cfg.paths.metrics_dir.mkdir(parents=True, exist_ok=True)

    train_with_folds, fold_summary = assign_stratified_folds(
        train_df,
        label_col=cfg.data.label_col,
        num_folds=cfg.modeling.cv_folds,
        seed=cfg.seed,
        key_col=cfg.data.id_col,
        fold_col=FOLD_COL,
    )
    train_with_folds = train_with_folds.cache()
    fold_ids = [entry["fold"] for entry in fold_summary["folds"]]
    all_rows: list[dict[str, Any]] = []
    all_fold_records: list[dict[str, Any]] = []
    all_fold_metadata: list[dict[str, Any]] = []
    best_by_model: dict[str, dict[str, Any]] = {}

    try:
        base_jobs = [
            {
                "model": key,
                "spec": spec,
                "configs": _expand_grid(spec.base_grid),
            }
            for key, spec in zoo.items()
        ]
        log(
            f"[cv] fold-local base comparison: {len(base_jobs)} models, "
            f"{sum(len(job['configs']) for job in base_jobs)} configs x {len(fold_ids)} folds"
        )
        stage_start = time.time()
        rows, fold_records, fold_meta = _run_stage_folds(
            cfg, inputs, train_with_folds, fold_ids, base_jobs, "base", log=log
        )
        all_rows.extend(rows)
        all_fold_records.extend(fold_records)
        all_fold_metadata.extend(fold_meta)
        for key, spec in zoo.items():
            model_rows = [row for row in rows if row["model"] == key]
            best = model_rows[0]
            best_by_model[key] = {
                "display_name": spec.display_name,
                "stage": "base",
                "best_params": json.loads(best["params"]),
                "best_pr_auc": best["pr_auc"],
                "best_pr_auc_std": best["pr_auc_std"],
            }
            log(f"[cv] {key} base best PR-AUC={best['pr_auc']:.4f}")
        pd.DataFrame(all_rows).to_csv(results_path, index=False)
        pd.DataFrame(all_fold_records).to_csv(fold_results_path, index=False)
        log(f"[cv] base stage finished in {time.time() - stage_start:.0f}s")

        top_keys = sorted(
            best_by_model, key=lambda key: best_by_model[key]["best_pr_auc"], reverse=True
        )[: cfg.modeling.top_k_models]
        log(f"[cv] extended tuning for: {top_keys}")
        extended_jobs = [
            {
                "model": key,
                "spec": zoo[key],
                "configs": _expand_grid(zoo[key].extended_grid),
            }
            for key in top_keys
        ]
        stage_start = time.time()
        rows, fold_records, fold_meta = _run_stage_folds(
            cfg, inputs, train_with_folds, fold_ids, extended_jobs, "extended", log=log
        )
        all_rows.extend(rows)
        all_fold_records.extend(fold_records)
        all_fold_metadata.extend(fold_meta)
        for key in top_keys:
            model_rows = [row for row in rows if row["model"] == key]
            best = model_rows[0]
            if best["pr_auc"] > best_by_model[key]["best_pr_auc"]:
                best_by_model[key] = {
                    "display_name": zoo[key].display_name,
                    "stage": "extended",
                    "best_params": json.loads(best["params"]),
                    "best_pr_auc": best["pr_auc"],
                    "best_pr_auc_std": best["pr_auc_std"],
                }
            log(f"[cv] {key} extended best PR-AUC={best['pr_auc']:.4f}")
        pd.DataFrame(all_rows).to_csv(results_path, index=False)
        pd.DataFrame(all_fold_records).to_csv(fold_results_path, index=False)
        log(f"[cv] extended stage finished in {time.time() - stage_start:.0f}s")
    finally:
        train_with_folds.unpersist()

    # Assign a final rank per model/stage (rank 1 = best config of that stage).
    ranked_rows: list[dict[str, Any]] = []
    all_rows.sort(
        key=lambda row: (
            row["stage"],
            row["model"],
            -row["pr_auc"],
            row["params"],
        )
    )
    rank_counters: dict[tuple[str, str], int] = {}
    for row in all_rows:
        key = (row["stage"], row["model"])
        rank_counters[key] = rank_counters.get(key, 0) + 1
        ranked_rows.append({**row, "rank": rank_counters[key]})
    pd.DataFrame(ranked_rows).to_csv(results_path, index=False)

    cfg_sha = config_sha256(cfg)
    fold_metadata_payload = {
        "seed": cfg.seed,
        "cv_folds": cfg.modeling.cv_folds,
        "feature_source": inputs.source,
        "low_income_quantile": cfg.features.low_income_quantile,
        "fold_assignment": fold_summary,
        "folds": all_fold_metadata,
        "config_sha256": cfg_sha,
        "clean_content_sha256": clean_content_sha256(cfg),
        "split_summary_sha256": split_summary_sha256(cfg),
        "note": "Each fold threshold, preprocessor and class weight is fitted on Train minus that fold only.",
    }
    write_json(cfg.paths.metrics_dir / "cv_fold_metadata.json", fold_metadata_payload)

    champion_key = max(best_by_model, key=lambda key: best_by_model[key]["best_pr_auc"])
    cv_info = cv_fingerprint(cfg)
    champion = {
        "model": champion_key,
        "display_name": best_by_model[champion_key]["display_name"],
        "stage": best_by_model[champion_key]["stage"],
        "cv_pr_auc": best_by_model[champion_key]["best_pr_auc"],
        "cv_pr_auc_std": best_by_model[champion_key]["best_pr_auc_std"],
        "params": best_by_model[champion_key]["best_params"],
        "seed": cfg.seed,
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "metric": "mean out-of-fold Spark BinaryClassificationEvaluator areaUnderPR",
        "ranking": [
            {
                "model": key,
                "cv_pr_auc": value["best_pr_auc"],
                "cv_pr_auc_std": value["best_pr_auc_std"],
                "stage": value["stage"],
                "params": value["best_params"],
            }
            for key, value in sorted(
                best_by_model.items(), key=lambda kv: kv[1]["best_pr_auc"], reverse=True
            )
        ],
        "cv_fingerprint": cv_info["fingerprint"],
        "cv_fingerprint_components": cv_info["components"],
        "fold_summary": fold_summary,
        "code_version": cv_info["components"]["code_version"],
    }
    write_json(cfg.paths.metrics_dir / "champion.json", champion)
    log(f"[cv] champion: {champion_key} ({champion['display_name']}) PR-AUC={champion['cv_pr_auc']:.4f}")
    return champion


# ---------------------------------------------------------------------------
# Champion-specific stages (outer Train -> Validation only)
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
    """Sweep the positive-class weight multiplier on Validation (Train-only fit)."""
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
        pr_auc = float(_evaluator(cfg).evaluate(predictions))
        roc_auc = float(_evaluator(cfg, "areaUnderROC").evaluate(predictions))
        records.append(
            {"multiplier": multiplier, "val_pr_auc": pr_auc, "val_roc_auc": roc_auc, "weights": stats}
        )
        log(f"[weight] multiplier={multiplier}: val PR-AUC={pr_auc:.4f} ROC-AUC={roc_auc:.4f}")
        if best is None or pr_auc > best["val_pr_auc"]:
            best = {
                "multiplier": multiplier,
                "val_pr_auc": pr_auc,
                "val_roc_auc": roc_auc,
                "weights": stats,
                "model": model,
            }
    pd.DataFrame(
        [{k: v for k, v in record.items() if k != "weights"} for record in records]
    ).to_csv(cfg.paths.metrics_dir / "weight_sweep.csv", index=False)
    assert best is not None
    return best


def tune_threshold(
    cfg: AppConfig, model, validation_df: DataFrame
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float], dict[str, Any]]:
    """Choose threshold/Platt on Validation predictions of the frozen Model A."""
    pdf = _collect_predictions(model.transform(validation_df), cfg)
    y_true = pdf[cfg.data.label_col].to_numpy()
    y_prob = pdf["probability_raw"].to_numpy()
    info = evaluation.choose_thresholds(
        y_true,
        y_prob,
        recall_floor=cfg.modeling.recall_floor,
        cost_fn=cfg.modeling.cost_fn,
        cost_fp=cfg.modeling.cost_fp,
    )
    evaluation.save_json(info, cfg.paths.metrics_dir / "thresholds.json")
    official = decision_policy.apply_policy(y_prob, info["primary_threshold"])
    validation_metrics = evaluation.metric_suite(
        y_true,
        y_prob,
        info["primary_threshold"],
        cfg.modeling.cost_fn,
        cfg.modeling.cost_fp,
        y_pred=official,
    )
    evaluation.save_json(validation_metrics, cfg.paths.metrics_dir / "validation_metrics.json")

    platt = evaluation.fit_platt(y_true, y_prob)
    threshold_calibrated = decision_policy.platt_threshold(info["primary_threshold"], platt)
    provisional = decision_policy.build_policy(info, platt)
    boundary = decision_policy.boundary_equivalence(y_prob, provisional)
    evaluation.save_json(
        {
            **platt,
            "threshold_raw": info["primary_threshold"],
            "threshold_calibrated": threshold_calibrated,
            "fitted_on": "validation_predictions_of_model_A",
            "boundary_equivalence_validation": boundary,
        },
        cfg.paths.metrics_dir / "platt_calibration.json",
    )
    return info, pdf, platt, boundary


def save_selected_model(
    cfg: AppConfig,
    model: PipelineModel,
    champion: dict[str, Any],
    multiplier: float,
    train_rows: int,
    weight_stats: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist frozen Model A (trained on outer Train only) and its provenance."""
    model_path = cfg.paths.models_dir / "loan_default_pipeline"
    model.write().overwrite().save(str(model_path))
    metadata = {
        "selected_model": "Model A (frozen; no Train+Validation refit)",
        "champion": champion,
        "multiplier": multiplier,
        "weights": weight_stats or {},
        "trained_on": "train",
        "trained_on_rows": int(train_rows),
        "train_validation_refit": False,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "path": str(model_path),
        **(extra_metadata or {}),
    }
    write_json(cfg.paths.models_dir / "final_model_metadata.json", metadata)
    return metadata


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

    Partial-coordinate diagnostic only: it is not incremental evidence for a
    feature group (see metric_definitions.permutation_importance).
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
    policy: dict[str, Any] | None = None,
    model_version: str | None = None,
    artifact_fingerprint: str | None = None,
    champion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate frozen Model A once on the sealed Test split and persist everything."""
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

    if policy is None:
        policy = decision_policy.build_policy(
            threshold_info, platt, model_version=model_version, artifact_fingerprint=artifact_fingerprint
        )
    decision_policy.validate_policy(policy)
    threshold_raw = float(policy["threshold_raw"])
    threshold_calibrated = float(policy["threshold_calibrated"])
    y_true = pdf[cfg.data.label_col].to_numpy()
    y_prob = pdf["probability_raw"].to_numpy()
    if pdf["probability_raw"].isna().any() or not np.isfinite(y_prob).all():
        raise ValueError("Spark produced non-finite raw probabilities on Test")
    official = decision_policy.apply_policy(y_prob, threshold_raw)
    calibrated_probability = (
        evaluation.apply_platt(y_prob, platt["a"], platt["b"]) if platt else y_prob.copy()
    )
    if not np.isfinite(calibrated_probability).all():
        raise ValueError("calibrated probabilities contain non-finite values")

    pdf["probability_calibrated"] = calibrated_probability
    pdf["prediction_official"] = official.astype(int)
    pdf["threshold_raw"] = threshold_raw
    pdf["threshold_calibrated"] = threshold_calibrated
    pdf["decision_threshold_space"] = policy["decision_threshold_space"]
    pdf["policy_version"] = policy["policy_version"]
    pdf["model_version"] = model_version or policy.get("model_version") or ""
    pdf["artifact_fingerprint"] = artifact_fingerprint or policy.get("artifact_fingerprint") or ""

    # Persist the prediction artifact first (atomic replace), then metrics.
    prediction_path = predictions_dir / "test_predictions.parquet"
    tmp_path = predictions_dir / "test_predictions.parquet.tmp"
    pdf.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, prediction_path)

    metrics = evaluation.metric_suite(
        y_true,
        y_prob,
        threshold_raw,
        cfg.modeling.cost_fn,
        cfg.modeling.cost_fp,
        y_pred=official,
    )
    confidence = evaluation.bootstrap_ci(
        y_true,
        y_prob,
        threshold_raw,
        iters=cfg.modeling.bootstrap_iters,
        seed=cfg.seed,
        y_pred=official,
    )
    calibrated_metrics = evaluation.metric_suite(
        y_true,
        calibrated_probability,
        threshold_calibrated,
        cfg.modeling.cost_fn,
        cfg.modeling.cost_fp,
        y_pred=official,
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
            evaluation.segment_metrics(pdf, column, threshold_raw, cfg.data.label_col, "probability_raw")
            for column in protected
        ],
        ignore_index=True,
    )
    segments.to_csv(metrics_dir / "segment_metrics.csv", index=False)
    fairness = evaluation.fairness_report(
        pdf, protected, threshold_raw, cfg.data.label_col, "probability_raw"
    )
    errors = evaluation.error_profile(
        pdf,
        list(inputs.numeric_cols),
        list(inputs.categorical_cols),
        threshold_raw,
        cfg.data.label_col,
        "probability_raw",
    )
    errors["numeric"].to_csv(metrics_dir / "error_profile_numeric.csv", index=False)
    errors["categorical"].to_csv(metrics_dir / "error_profile_categorical.csv", index=False)

    # Permutation importance on a bounded sample of the assembled Test features.
    preprocessing = PipelineModel(stages=model.stages[:-1])
    classifier = model.stages[-1]
    assembled = preprocessing.transform(test_df)
    if hasattr(classifier, "featureImportances"):
        importance_vector = classifier.featureImportances.toArray()
    elif hasattr(classifier, "coefficients"):
        importance_vector = np.abs(classifier.coefficients.toArray())
    else:
        importance_vector = np.ones(len(inputs.numeric_cols))
    if inputs.source == "team_pipeline":
        numeric_names = list(NUMERIC_COLS) + list(ENGINEERED_COLS)
    else:
        numeric_names = list(inputs.numeric_cols)
    numeric_count = min(len(numeric_names), len(importance_vector))
    top_indices = np.argsort(-importance_vector[:numeric_count])[:6]
    feature_indices = [(int(i), numeric_names[int(i)]) for i in sorted(top_indices)]
    importance = permutation_importance(
        classifier,
        assembled,
        cfg,
        feature_indices,
        repeats=max(1, cfg.modeling.permutation_repeats - 1),
    )
    importance.to_csv(metrics_dir / "permutation_importance.csv", index=False)

    figure_paths = {
        "pr_curve": evaluation.plot_pr_curve(y_true, y_prob, threshold_raw, figures_dir / "eval_pr_curve.png"),
        "roc_curve": evaluation.plot_roc_curve(y_true, y_prob, figures_dir / "eval_roc_curve.png"),
        "calibration": evaluation.plot_calibration(
            calibration, figures_dir / "eval_calibration.png", calibrated=calibrated_table
        ),
        "confusion": evaluation.plot_confusion(metrics, figures_dir / "eval_confusion_matrix.png"),
        "score_distribution": evaluation.plot_score_distribution(
            pdf,
            threshold_raw,
            figures_dir / "eval_score_distribution.png",
            prob_col="probability_raw",
            label_col=cfg.data.label_col,
        ),
        "segment_recall": evaluation.plot_segment_recall(segments, figures_dir / "eval_segment_recall.png"),
        "permutation_importance": evaluation.plot_permutation_importance(
            importance, figures_dir / "eval_permutation_importance.png"
        ),
    }

    assumptions = {
        "operating_policy": policy["policy_name"],
        "decision_rule": policy["decision_rule"],
        "decision_threshold_space": policy["decision_threshold_space"],
        "recall_floor": cfg.modeling.recall_floor,
        "cost_fn": cfg.modeling.cost_fn,
        "cost_fp": cfg.modeling.cost_fp,
        "predicted_positive_meaning": "risk flag for predicted default, not credit approval",
        "fairness_note": "descriptive subgroup disparity metrics only; not a legal or causal fairness determination",
        "permutation_importance_note": "partial-coordinate PR-AUC drop; not incremental evidence for a feature group",
        "eda_shortlist_used": False,
        "threshold_and_calibration_fitted_on": "validation predictions of frozen Model A",
        "test_usage": "single final evaluation only",
        "metric_suite": {
            "cv_pr_auc": "mean out-of-fold Spark BinaryClassificationEvaluator areaUnderPR",
            "test_pr_auc": "sklearn average_precision_score on sealed test",
            "test_roc_auc": "sklearn roc_auc_score on sealed test",
        },
    }
    payload: dict[str, Any] = {
        "metrics": metrics,
        "bootstrap_95ci": confidence,
        "threshold_policy": threshold_info,
        "decision_policy": policy,
        "policy_version": policy["policy_version"],
        "model_version": model_version,
        "artifact_fingerprint": artifact_fingerprint,
        "metric_definitions": evaluation.METRIC_DEFINITIONS,
        "assumptions": assumptions,
        "official_prediction_consistency": {
            "n": int(len(y_true)),
            "mismatches": int(np.sum(official != (y_prob >= threshold_raw).astype(int))),
            "rule": "prediction_official == (probability_raw >= threshold_raw)",
        },
        "boundary_equivalence_test": decision_policy.boundary_equivalence(y_prob, policy),
        "prediction_artifact": {
            "path": str(prediction_path),
            "rows": int(len(pdf)),
            "columns": list(pdf.columns),
        },
        "champion": {
            "model": (champion or {}).get("model"),
            "cv_pr_auc": (champion or {}).get("cv_pr_auc"),
            "cv_fingerprint": (champion or {}).get("cv_fingerprint"),
        },
        "fairness": fairness,
        "error_outcome_counts": errors["outcome_counts"],
        "calibration_platt": {
            "platt": platt,
            "threshold_raw": threshold_raw,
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
# Feature ablation (MINOR-02; Train CV only, never Test)
# ---------------------------------------------------------------------------


ABLATION_VARIANTS = ("original_only", "original_plus_5_engineered")


def run_feature_ablation(
    cfg: AppConfig,
    inputs: FeatureInputs,
    champion: dict[str, Any],
    train_df: DataFrame,
    log=print,
) -> dict[str, Any]:
    """Compare original features vs original + 5 engineered features on Train CV.

    Uses the same deterministic stratified folds, fold-local preprocessing and
    class weights, champion LR parameters and Spark areaUnderPR evaluator. The
    Validation and sealed Test splits are never read. Results are written to
    outputs/metrics/ablation_results.csv (per-fold metrics and deltas) and
    ablation_summary.json.
    """
    if inputs.source != "team_pipeline":
        raise ValueError(
            "feature ablation compares original features with the merged Task-2 "
            "engineered features and requires feature_source='team_pipeline'"
        )
    spec = model_zoo(cfg.seed)[champion["model"]]
    metrics_dir = cfg.paths.metrics_dir
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_with_folds, fold_summary = assign_stratified_folds(
        train_df,
        label_col=cfg.data.label_col,
        num_folds=cfg.modeling.cv_folds,
        seed=cfg.seed,
        key_col=cfg.data.id_col,
        fold_col=FOLD_COL,
    )
    train_with_folds = train_with_folds.cache()
    fold_ids = [entry["fold"] for entry in fold_summary["folds"]]
    fold_records: list[dict[str, Any]] = []
    try:
        for fold, fold_train, fold_valid in fold_frames(train_with_folds, fold_ids, FOLD_COL):
            fold_train_rows = int(fold_train.count())
            fold_validation_rows = int(fold_valid.count())
            scores: dict[str, float] = {}
            for variant in ABLATION_VARIANTS:
                threshold = None
                if variant == "original_only":
                    stages = build_preprocessing(inputs.numeric_cols, inputs.categorical_cols, True)
                else:
                    threshold = compute_low_income_threshold(
                        fold_train, quantile=cfg.features.low_income_quantile
                    )
                    stages = build_full_stages(threshold)
                preprocessor = Pipeline(stages=stages).fit(fold_train)
                weighted_train, _ = add_class_weight(
                    preprocessor.transform(fold_train), cfg.data.label_col, 1.0
                )
                weighted_train = weighted_train.cache()
                prepared_valid = preprocessor.transform(fold_valid).cache()
                try:
                    classifier = _make_classifier(spec, inputs, cfg, champion["params"])
                    start = time.time()
                    fitted = Pipeline(stages=[classifier]).fit(weighted_train)
                    fit_seconds = time.time() - start
                    pr_auc = float(_evaluator(cfg).evaluate(fitted.transform(prepared_valid)))
                finally:
                    weighted_train.unpersist()
                    prepared_valid.unpersist()
                scores[variant] = pr_auc
                fold_records.append(
                    {
                        "variant": variant,
                        "fold": int(fold),
                        "pr_auc": pr_auc,
                        "delta_vs_original": None,
                        "fold_train_rows": fold_train_rows,
                        "fold_validation_rows": fold_validation_rows,
                        "low_income_threshold": threshold,
                        "fit_seconds": round(fit_seconds, 3),
                        "decision_basis": "train_cv_only_never_test",
                    }
                )
            delta = scores["original_plus_5_engineered"] - scores["original_only"]
            for record in fold_records[-len(ABLATION_VARIANTS):]:
                record["delta_vs_original"] = (
                    delta if record["variant"] == "original_plus_5_engineered" else 0.0
                )
            log(
                f"[ablation] fold={fold} original={scores['original_only']:.4f} "
                f"engineered={scores['original_plus_5_engineered']:.4f} delta={delta:+.4f}"
            )
    finally:
        train_with_folds.unpersist()

    results = pd.DataFrame(fold_records).sort_values(["variant", "fold"]).reset_index(drop=True)
    results.to_csv(metrics_dir / "ablation_results.csv", index=False)
    variants: dict[str, dict[str, float]] = {}
    for variant in ABLATION_VARIANTS:
        subset = results[results["variant"] == variant]
        variants[variant] = {
            "mean_pr_auc": float(subset["pr_auc"].mean()),
            "std_pr_auc": float(subset["pr_auc"].std(ddof=0)),
            "folds": int(len(subset)),
        }
    deltas = results[results["variant"] == "original_plus_5_engineered"]["delta_vs_original"]
    summary = {
        "variants": variants,
        "mean_delta_engineered_minus_original": float(deltas.mean()),
        "std_delta": float(deltas.std(ddof=0)),
        "champion_model": champion["model"],
        "champion_params": champion["params"],
        "cv_folds": cfg.modeling.cv_folds,
        "seed": cfg.seed,
        "fold_assignment": fold_summary,
        "decision_basis": "train_cv_only_never_test",
        "note": (
            "Controlled Train-CV comparison only; no production change is made "
            "automatically and the sealed Test split is never read."
        ),
        "results_path": str(metrics_dir / "ablation_results.csv"),
    }
    write_json(metrics_dir / "ablation_summary.json", summary)
    return summary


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
                metadata={"features": feature_meta},
            )
    return load_feature_inputs(spark, cfg, df=splits["train"])


def run_modeling(cfg: AppConfig, spark, reuse_cv: bool = False, log=print) -> dict[str, Any]:
    """End-to-end modeling stage: fold-local CV -> Model A -> policy -> Test."""
    ensure_output_dirs(cfg)
    splits = load_splits(cfg, spark)
    inputs = _feature_inputs_for_modeling(cfg, spark, splits)
    train_df = splits["train"].cache()
    train_rows = int(train_df.count())

    try:
        external_stages = None
        team_metadata: dict[str, object] = {}
        if inputs.source == "team_pipeline":
            external_stages, team_metadata = build_team_stages(cfg, train_df)
            write_json(cfg.paths.metrics_dir / "team_feature_metadata.json", team_metadata)
            log(
                f"[features] merged Task-2 pipeline: {len(external_stages)} stages, "
                f"outer-train low-income threshold={team_metadata['low_income_threshold']:.2f}"
            )

        champion_path = cfg.paths.metrics_dir / "champion.json"
        if reuse_cv and champion_path.exists():
            champion = json.loads(champion_path.read_text(encoding="utf-8"))
            verify_cv_fingerprint(champion, cfg, log=log)
            log(f"[cv] reusing champion from {champion_path}: {champion['model']}")
        else:
            if reuse_cv:
                log(f"[cv] --reuse-cv set but {champion_path} does not exist; running fresh CV")
            champion = run_model_comparison(
                cfg, inputs, train_df, external_stages=None, log=log
            )

        cv_info = cv_fingerprint(cfg)
        if champion.get("cv_fingerprint") not in (None, cv_info["fingerprint"]):
            raise ValueError("champion.json cv_fingerprint is stale relative to the current run")
        model_version = f"{champion['model']}@{cv_info['fingerprint'][:12]}"

        best_weight = select_weight_multiplier(
            cfg, inputs, champion, train_df, splits["validation"], external_stages=external_stages, log=log
        )
        threshold_info, _, platt, boundary_val = tune_threshold(
            cfg, best_weight["model"], splits["validation"]
        )
        log(
            f"[threshold] primary={threshold_info['primary_threshold']:.4f} "
            f"({threshold_info['primary_policy']}); validation raw-vs-calibrated boundary "
            f"mismatches={boundary_val['mismatches']}"
        )

        policy = decision_policy.build_policy(threshold_info, platt, model_version=model_version)
        write_policy(cfg.paths.models_dir / POLICY_FILE, policy)

        classifier_model = best_weight["model"].stages[-1]
        feature_stage_fingerprint = sha256_json(
            {
                "features": resolved_feature_metadata(inputs),
                "team_features": team_metadata,
                "outer_low_income_threshold": team_metadata.get("low_income_threshold"),
            }
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "artifact_id": model_version,
            "model_version": model_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit(),
            "config_sha256": config_sha256(cfg),
            "clean_content_sha256": clean_content_sha256(cfg),
            "split_summary_sha256": split_summary_sha256(cfg),
            "feature_source": inputs.source,
            "feature_stage_fingerprint": feature_stage_fingerprint,
            "low_income_threshold": team_metadata.get("low_income_threshold"),
            "numeric_cols": list(inputs.numeric_cols),
            "categorical_cols": list(inputs.categorical_cols),
            "vector_col": inputs.vector_col,
            "classifier": {
                "class": type(classifier_model).__name__,
                "model_key": champion["model"],
                "params": champion["params"],
                "weight_multiplier": best_weight["multiplier"],
            },
            "vocabularies": {},
            "normalization": normalization_rules(),
            "unknown_category_policy": "len(vocabulary) for every categorical column (Spark handleInvalid=keep)",
            "imputer_medians": None,
            "scaler_mean": None,
            "scaler_std": None,
            "policy_name": policy["policy_name"],
            "policy_version": policy["policy_version"],
            "threshold_raw": policy["threshold_raw"],
            "threshold_calibrated": policy["threshold_calibrated"],
            "platt": decision_policy.validate_platt(platt),
            "policy_sha256": policy_body_sha256(policy),
            "runtime_versions": runtime_versions(),
            "supported_modes": ["spark_pipeline"],
            "unsupported_modes": ["torch_tree_export", "artifact_vector_export"],
            "parity": None,
        }
        manifest_path = write_manifest(cfg.paths.models_dir / MANIFEST_FILE, manifest)
        manifest = load_manifest(manifest_path)
        artifact_fingerprint = manifest["artifact_fingerprint"]
        policy = {
            **policy,
            "model_version": model_version,
            "artifact_fingerprint": artifact_fingerprint,
        }
        write_policy(cfg.paths.models_dir / POLICY_FILE, policy)

        metadata = save_selected_model(
            cfg,
            best_weight["model"],
            champion,
            best_weight["multiplier"],
            train_rows,
            weight_stats=best_weight["weights"],
            extra_metadata={
                "model_version": model_version,
                "artifact_fingerprint": artifact_fingerprint,
                "cv_fingerprint": cv_info["fingerprint"],
                "policy_path": str(cfg.paths.models_dir / POLICY_FILE),
                "manifest_path": str(cfg.paths.models_dir / MANIFEST_FILE),
                "feature_source": inputs.source,
            },
        )
        payload = evaluate_holdout(
            cfg,
            inputs,
            best_weight["model"],
            splits["test"],
            threshold_info,
            platt,
            policy=policy,
            model_version=model_version,
            artifact_fingerprint=artifact_fingerprint,
            champion=champion,
        )

        summary = {
            "champion": champion["model"],
            "champion_display_name": champion["display_name"],
            "cv_pr_auc": champion["cv_pr_auc"],
            "cv_pr_auc_spark_areaUnderPR": champion["cv_pr_auc"],
            "weight_multiplier": best_weight["multiplier"],
            "validation_pr_auc_at_multiplier": best_weight["val_pr_auc"],
            "threshold": threshold_info["primary_threshold"],
            "threshold_raw": policy["threshold_raw"],
            "threshold_calibrated": policy["threshold_calibrated"],
            "feature_source": inputs.source,
            "team_features": team_metadata,
            "trained_on": "train",
            "trained_on_rows": train_rows,
            "train_validation_refit": False,
            "test_pr_auc": payload["metrics"]["pr_auc"],
            "test_pr_auc_sklearn_average_precision": payload["metrics"]["pr_auc"],
            "test_roc_auc": payload["metrics"]["roc_auc"],
            "test_f1": payload["metrics"]["f1"],
            "test_recall": payload["metrics"]["recall"],
            "test_precision": payload["metrics"]["precision"],
            "model_path": metadata["path"],
            "model_version": model_version,
            "artifact_fingerprint": artifact_fingerprint,
            "cv_fingerprint": cv_info["fingerprint"],
            "policy_version": policy["policy_version"],
            "decision_policy": policy,
            "metric_definitions": evaluation.METRIC_DEFINITIONS,
            "assumptions": payload["assumptions"],
            "manifest_path": str(cfg.paths.models_dir / MANIFEST_FILE),
            "policy_path": str(cfg.paths.models_dir / POLICY_FILE),
        }
        write_json(cfg.paths.metrics_dir / "modeling_summary.json", summary)
        log(
            f"[done] test PR-AUC={summary['test_pr_auc']:.4f} ROC-AUC={summary['test_roc_auc']:.4f} "
            f"F1={summary['test_f1']:.4f}"
        )
        return summary
    finally:
        train_df.unpersist()
