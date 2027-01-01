"""Tests for fold-local CV, frozen Model A, holdout policy consistency and ablation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression, LogisticRegressionModel
from pyspark.sql import functions as F

from src import decision_policy, evaluation, training
from src.artifact_bundle import cv_fingerprint, verify_cv_fingerprint
from src.config import ensure_output_dirs
from src.cv import assign_stratified_folds, fold_frames
from src.feature_adapter import build_team_stages, load_feature_inputs
from src.features import ENGINEERED_COLS, compute_low_income_threshold
from src.models import ModelSpec, build_pipeline, model_zoo, set_classifier_params


def _labelled_frame(base: pd.DataFrame, repeats: int = 3, seed: int = 5) -> pd.DataFrame:
    """Concatenated copies with a deterministic, learnable default signal."""
    rng = np.random.default_rng(seed)
    frames = []
    for copy_index in range(repeats):
        part = base.copy()
        part["LoanID"] = [f"L{copy_index}_{i:05d}" for i in range(len(part))]
        logit = (
            -6.0
            + 0.25 * (part["InterestRate"].to_numpy() - 12.0)
            - 0.00003 * (part["Income"].to_numpy() - 80_000.0)
            - 0.012 * (part["CreditScore"].to_numpy() - 550.0)
        )
        part["Default"] = (rng.random(len(part)) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def _tmp_cfg(cfg, tmp_path: Path, **modeling_overrides):
    defaults = {
        "cv_folds": 2,
        "bootstrap_iters": 20,
        "calibration_bins": 5,
        "permutation_sample": 40,
        "permutation_repeats": 1,
        "positive_weight_multipliers": (1.0,),
        "top_k_models": 1,
    }
    defaults.update(modeling_overrides)
    modeling = replace(cfg.modeling, **defaults)
    return replace(
        cfg,
        paths=replace(
            cfg.paths,
            processed_dir=tmp_path / "processed",
            outputs_dir=tmp_path / "outputs",
            figures_dir=tmp_path / "figures",
            tables_dir=tmp_path / "tables",
            metrics_dir=tmp_path / "metrics",
            models_dir=tmp_path / "models",
        ),
        modeling=modeling,
    )


def _tiny_lr_zoo(seed: int):
    return {
        "lr": ModelSpec(
            name="lr",
            display_name="Logistic Regression (test grid)",
            factory=lambda: LogisticRegression(maxIter=40),
            base_grid={"regParam": [0.0]},
            extended_grid={"regParam": [0.1]},
            needs_scaling=True,
        )
    }


def test_stratified_fold_assignment_is_deterministic_and_balanced(spark, valid_loan_df):
    pdf = _labelled_frame(valid_loan_df, repeats=2)
    sdf = spark.createDataFrame(pdf)
    first, summary = assign_stratified_folds(
        sdf, "Default", 4, 42, key_col="LoanID", fold_col="_fold"
    )
    second, summary_again = assign_stratified_folds(
        sdf, "Default", 4, 42, key_col="LoanID", fold_col="_fold"
    )
    assert summary == summary_again
    mapping_first = dict(first.select("LoanID", "_fold").collect())
    mapping_second = dict(second.select("LoanID", "_fold").collect())
    assert mapping_first == mapping_second
    assert summary["rows"] == len(pdf)
    assert [entry["fold"] for entry in summary["folds"]] == [0, 1, 2, 3]
    defaults = [entry["defaults"] for entry in summary["folds"]]
    non_defaults = [entry["non_defaults"] for entry in summary["folds"]]
    assert max(defaults) - min(defaults) <= 1
    assert max(non_defaults) - min(non_defaults) <= 1
    assert sum(entry["rows"] for entry in summary["folds"]) == len(pdf)

    for fold, fold_train, fold_valid in fold_frames(first, [0, 1, 2, 3], "_fold"):
        assert fold_valid.filter(F.col("_fold") != fold).count() == 0
        assert fold_train.filter(F.col("_fold") == fold).count() == 0
        assert fold_train.count() + fold_valid.count() == len(pdf)


def test_stratified_folds_require_enough_rows_per_class(spark, valid_loan_df):
    pdf = valid_loan_df.head(10).copy()
    pdf["Default"] = [0] * 8 + [1] * 2
    with pytest.raises(ValueError, match="not enough rows per class"):
        assign_stratified_folds(spark.createDataFrame(pdf), "Default", 5, 42, key_col="LoanID")


def test_fold_local_threshold_and_weights_depend_only_on_fold_train(spark, cfg, valid_loan_df):
    pdf = _labelled_frame(valid_loan_df, repeats=2)
    sdf = spark.createDataFrame(pdf)
    assigned, _ = assign_stratified_folds(sdf, "Default", 2, 42, key_col="LoanID", fold_col="_fold")
    fold_frames_list = list(fold_frames(assigned, [0, 1], "_fold"))
    fold_train_0 = fold_frames_list[0][1]
    fold_valid_0 = fold_frames_list[0][2]
    fold_train_1 = fold_frames_list[1][1]

    threshold_0 = compute_low_income_threshold(fold_train_0, quantile=cfg.features.low_income_quantile)
    threshold_1 = compute_low_income_threshold(fold_train_1, quantile=cfg.features.low_income_quantile)
    expected_0 = float(
        fold_train_0.approxQuantile("Income", [cfg.features.low_income_quantile], 0.0)[0]
    )
    assert threshold_0 == pytest.approx(expected_0, abs=1e-6)
    # The threshold lies between the neighbouring order statistics of the fold-train incomes.
    income_0 = sorted(row["Income"] for row in fold_train_0.select("Income").collect())
    lower_index = int(np.floor(cfg.features.low_income_quantile * (len(income_0) - 1)))
    assert income_0[lower_index] <= threshold_0 <= income_0[lower_index + 1]

    # Changing the validation slice does not enter the fold-train statistic.
    shifted_valid = fold_valid_0.withColumn("Income", F.col("Income") * 1000)
    assert shifted_valid.count() == fold_valid_0.count()
    inputs = load_feature_inputs(spark, cfg, df=fold_train_0)
    spec = model_zoo(cfg.seed)["lr"]
    first_pre, first_meta = training._fit_fold_preprocessor(cfg, inputs, fold_train_0, "team_pipeline", spec)
    second_pre, second_meta = training._fit_fold_preprocessor(cfg, inputs, fold_train_0, "team_pipeline", spec)
    assert first_meta["low_income_threshold"] == second_meta["low_income_threshold"] == pytest.approx(threshold_0)
    # The fitted SQLTransformer embeds the fold-train threshold.
    statement_first = first_pre.stages[0].getStatement()
    statement_second = second_pre.stages[0].getStatement()
    assert statement_first == statement_second
    assert str(threshold_0) in statement_first

    _, weights_0 = training.add_class_weight(fold_train_0, "Default", 1.0)
    _, weights_0_again = training.add_class_weight(fold_train_0, "Default", 1.0)
    assert weights_0 == weights_0_again
    expected_positive = weights_0["counts"]["1.0"]
    expected_negative = weights_0["counts"]["0.0"]
    assert weights_0["weight_positive"] == pytest.approx(
        (expected_positive + expected_negative) / (2 * expected_positive)
    )
    # A fold-train with a different label frequency gets different class weights.
    flipped = pdf.copy()
    flipped["Default"] = np.where(flipped.index % 2 == 0, 1, 0)
    _, weights_different = training.add_class_weight(spark.createDataFrame(flipped), "Default", 1.0)
    assert weights_different["weight_positive"] != pytest.approx(weights_0["weight_positive"])
    # A frame with a shifted income distribution yields a shifted threshold.
    threshold_full = compute_low_income_threshold(sdf, cfg.features.low_income_quantile)
    shifted = sdf.withColumn("Income", F.col("Income") * 10)
    assert compute_low_income_threshold(shifted, cfg.features.low_income_quantile) == pytest.approx(
        threshold_full * 10, abs=1e-6
    )


def test_run_model_comparison_uses_deterministic_fold_local_cv(
    spark, tmp_path, cfg, valid_loan_df, monkeypatch
):
    tmp_cfg = _tmp_cfg(cfg, tmp_path)
    ensure_output_dirs(tmp_cfg)
    pdf = _labelled_frame(valid_loan_df, repeats=2)
    sdf = spark.createDataFrame(pdf)
    train = sdf.limit(240).cache()
    try:
        inputs = load_feature_inputs(spark, tmp_cfg, df=train)
        monkeypatch.setattr(training, "model_zoo", _tiny_lr_zoo)
        champion = training.run_model_comparison(
            tmp_cfg, inputs, train, log=lambda *args, **kwargs: None
        )
    finally:
        train.unpersist()

    assert champion["model"] == "lr"
    assert champion["cv_fingerprint"] == cv_fingerprint(tmp_cfg)["fingerprint"]
    assert "cv_fingerprint_components" in champion
    assert "fold_summary" in champion
    assert champion["code_version"] == champion["cv_fingerprint_components"]["code_version"]
    champion_path = tmp_cfg.paths.metrics_dir / "champion.json"
    saved_champion = json.loads(champion_path.read_text(encoding="utf-8"))
    assert saved_champion["cv_fingerprint"] == champion["cv_fingerprint"]

    metadata = json.loads(
        (tmp_cfg.paths.metrics_dir / "cv_fold_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["fold_assignment"] == json.loads(json.dumps(champion["fold_summary"]))
    assert "Each fold threshold, preprocessor and class weight is fitted on Train minus that fold only." == metadata["note"]
    fold_entries = metadata["folds"]
    assert {entry["fold"] for entry in fold_entries} == {0, 1}
    thresholds = [
        entry["preprocessors"]["team_pipeline"]["low_income_threshold"] for entry in fold_entries
    ]
    assert all(np.isfinite(thresholds))
    # Each fold has its own fold-train rows/weights and Stage metadata.
    for entry in fold_entries:
        team = entry["preprocessors"]["team_pipeline"]
        assert team["preprocessor"] == "team_pipeline"
        assert team["weights"]["counts"]
        assert entry["fold_validation_rows"] > 0
        assert entry["fold_train_rows"] == 240 - entry["fold_validation_rows"]
        assert entry["fold_seconds"] >= 0
        assert "fold_train_rows" not in team
    fold_rows = pd.read_csv(tmp_cfg.paths.metrics_dir / "cv_fold_results.csv")
    assert set(fold_rows["fold"]) == {0, 1}
    assert set(fold_rows["stage"]) == {"base", "extended"}
    aggregated = pd.read_csv(tmp_cfg.paths.metrics_dir / "cv_results.csv")
    for _, row in aggregated.iterrows():
        subset = fold_rows[
            (fold_rows["model"] == row["model"]) & (fold_rows["params"] == row["params"])
        ]
        assert row["pr_auc"] == pytest.approx(subset["pr_auc"].mean(), abs=1e-12)
        assert row["n_folds"] == len(subset)

    # Re-running the fingerprint gate against the config passes; a changed config refuses reuse.
    verify_cv_fingerprint(saved_champion, tmp_cfg)
    changed = replace(tmp_cfg, seed=tmp_cfg.seed + 1)
    with pytest.raises(ValueError, match="refusing --reuse-cv"):
        verify_cv_fingerprint(saved_champion, changed)


def test_reuse_cv_fingerprint_rejects_missing_or_changed(cfg):
    info = cv_fingerprint(cfg)
    champion = {
        "cv_fingerprint": info["fingerprint"],
        "cv_fingerprint_components": info["components"],
    }
    assert verify_cv_fingerprint(champion, cfg) == info["fingerprint"]
    with pytest.raises(ValueError, match="no cv_fingerprint"):
        verify_cv_fingerprint({}, cfg)
    with pytest.raises(ValueError, match="refusing --reuse-cv.*seed"):
        verify_cv_fingerprint(champion, replace(cfg, seed=cfg.seed + 1))
    with pytest.raises(ValueError, match="refusing --reuse-cv.*config_sha256"):
        verify_cv_fingerprint(
            champion,
            replace(cfg, modeling=replace(cfg.modeling, cv_folds=cfg.modeling.cv_folds + 1)),
        )
    with pytest.raises(ValueError, match="refusing --reuse-cv.*feature_source"):
        verify_cv_fingerprint(
            champion,
            replace(cfg, input=replace(cfg.input, feature_source="raw")),
        )


def test_save_selected_model_marks_frozen_model_a_and_no_final_refit(tmp_path, cfg, spark, valid_loan_df):
    tmp_cfg = _tmp_cfg(cfg, tmp_path)
    ensure_output_dirs(tmp_cfg)
    sdf = spark.createDataFrame(_labelled_frame(valid_loan_df, repeats=1))
    spec = model_zoo(cfg.seed)["lr"]
    pipeline = build_pipeline(
        spec,
        tuple(tmp_cfg.data.numeric_cols),
        tuple(tmp_cfg.data.categorical_cols),
        tmp_cfg.data.label_col,
        weight_col=None,
    )
    set_classifier_params(pipeline, {"regParam": 0.01, "elasticNetParam": 0.0})
    model = pipeline.fit(sdf)
    metadata = training.save_selected_model(
        tmp_cfg,
        model,
        {"model": "lr", "display_name": "Logistic Regression", "params": {"regParam": 0.01}},
        1.0,
        123,
        extra_metadata={"model_version": "lr@abc", "artifact_fingerprint": "fp"},
    )
    assert metadata["trained_on"] == "train"
    assert metadata["trained_on_rows"] == 123
    assert metadata["train_validation_refit"] is False
    saved = json.loads(
        (tmp_cfg.paths.models_dir / "final_model_metadata.json").read_text(encoding="utf-8")
    )
    assert saved["trained_on"] == "train"
    assert saved["train_validation_refit"] is False
    assert saved["model_version"] == "lr@abc"
    reloaded = PipelineModel.load(str(tmp_cfg.paths.models_dir / "loan_default_pipeline"))
    assert isinstance(reloaded.stages[-1], LogisticRegressionModel)
    # The old Train+Validation refit helper must not exist in the run path.
    assert not hasattr(training, "fit_final_model")


def test_holdout_official_policy_parquet_consistency(spark, tmp_path, cfg, valid_loan_df):
    tmp_cfg = _tmp_cfg(cfg, tmp_path)
    ensure_output_dirs(tmp_cfg)
    pdf = _labelled_frame(valid_loan_df, repeats=3)
    sdf = spark.createDataFrame(pdf)
    assigned, _ = assign_stratified_folds(sdf, "Default", 5, 42, key_col="LoanID", fold_col="_part")
    train = assigned.filter(F.col("_part") != 0).filter(F.col("_part") != 1).cache()
    validation = assigned.filter(F.col("_part") == 0).cache()
    test = assigned.filter(F.col("_part") == 1).cache()
    try:
        inputs = load_feature_inputs(spark, tmp_cfg, df=train)
        stages, _ = build_team_stages(tmp_cfg, train)
        weighted, _ = training.add_class_weight(train, tmp_cfg.data.label_col, 1.0)
        spec = model_zoo(tmp_cfg.seed)["lr"]
        pipeline = build_pipeline(
            spec,
            inputs.numeric_cols,
            inputs.categorical_cols,
            tmp_cfg.data.label_col,
            weight_col="class_weight",
            external_stages=stages,
        )
        set_classifier_params(pipeline, {"regParam": 0.01, "elasticNetParam": 0.0})
        model = pipeline.fit(weighted)

        validation_pdf = training._collect_predictions(model.transform(validation), tmp_cfg)
        threshold_info = evaluation.choose_thresholds(
            validation_pdf[tmp_cfg.data.label_col].to_numpy(),
            validation_pdf["probability_raw"].to_numpy(),
            recall_floor=tmp_cfg.modeling.recall_floor,
            cost_fn=tmp_cfg.modeling.cost_fn,
            cost_fp=tmp_cfg.modeling.cost_fp,
        )
        platt = evaluation.fit_platt(
            validation_pdf[tmp_cfg.data.label_col].to_numpy(),
            validation_pdf["probability_raw"].to_numpy(),
        )
        policy = decision_policy.build_policy(threshold_info, platt, model_version="lr@test")
        payload = training.evaluate_holdout(
            tmp_cfg,
            inputs,
            model,
            test,
            threshold_info,
            platt,
            policy=policy,
            model_version="lr@test",
            artifact_fingerprint="fp-test",
            champion={"model": "lr", "cv_pr_auc": 0.5, "cv_fingerprint": "abc"},
        )
    finally:
        train.unpersist()
        validation.unpersist()
        test.unpersist()

    assert payload["official_prediction_consistency"]["mismatches"] == 0
    assert payload["policy_version"] == decision_policy.POLICY_VERSION
    assert payload["artifact_fingerprint"] == "fp-test"
    assert payload["assumptions"]["eda_shortlist_used"] is False
    assert payload["assumptions"]["threshold_and_calibration_fitted_on"] == (
        "validation predictions of frozen Model A"
    )
    assert "cv_pr_auc" in payload["metric_definitions"]
    assert "test_pr_auc" in payload["metric_definitions"]
    assert "subgroup_uncertainty" in payload["metric_definitions"]

    parquet_path = tmp_cfg.paths.outputs_dir / "predictions" / "test_predictions.parquet"
    predictions = pd.read_parquet(parquet_path)
    assert len(predictions) == payload["metrics"]["n"]
    expected_official = (predictions["probability_raw"] >= predictions["threshold_raw"]).astype(int)
    assert (predictions["prediction_official"] == expected_official).all()
    assert (predictions["policy_version"] == decision_policy.POLICY_VERSION).all()
    assert (predictions["decision_threshold_space"] == "raw_probability").all()
    assert (predictions["artifact_fingerprint"] == "fp-test").all()
    assert np.isfinite(predictions["probability_calibrated"]).all()

    y_true = predictions[tmp_cfg.data.label_col].to_numpy()
    y_pred = predictions["prediction_official"].to_numpy()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    assert payload["metrics"]["confusion_matrix"] == {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    assert payload["metrics"]["precision"] == pytest.approx(precision)
    assert payload["metrics"]["recall"] == pytest.approx(recall)
    assert payload["metrics"]["f1"] == pytest.approx(f1)

    saved_metrics = json.loads(
        (tmp_cfg.paths.metrics_dir / "test_metrics.json").read_text(encoding="utf-8")
    )
    assert saved_metrics["metrics"] == payload["metrics"]
    assert saved_metrics["decision_policy"]["threshold_raw"] == policy["threshold_raw"]
    segments = pd.read_csv(tmp_cfg.paths.metrics_dir / "segment_metrics.csv")
    assert {"n", "recall_tpr", "recall_ci_low", "recall_ci_high"}.issubset(segments.columns)
    defined = segments[segments["recall_tpr"].notna()]
    assert len(defined) > 0
    assert (defined["recall_ci_low"] <= defined["recall_tpr"]).all()
    assert (defined["recall_tpr"] <= defined["recall_ci_high"]).all()
    assert (tmp_cfg.paths.metrics_dir / "test_metrics.json").exists()
    assert (tmp_cfg.paths.figures_dir / "eval_confusion_matrix.png").stat().st_size > 0


def test_feature_ablation_uses_fold_local_cv_and_never_test(
    spark, tmp_path, cfg, valid_loan_df, monkeypatch
):
    tmp_cfg = _tmp_cfg(cfg, tmp_path, cv_folds=2)
    ensure_output_dirs(tmp_cfg)
    pdf = _labelled_frame(valid_loan_df, repeats=1)
    sdf = spark.createDataFrame(pdf)
    inputs = load_feature_inputs(spark, tmp_cfg, df=sdf)
    champion = {
        "model": "lr",
        "params": {"regParam": 0.01, "elasticNetParam": 0.0},
    }
    summary = training.run_feature_ablation(
        tmp_cfg, inputs, champion, sdf, log=lambda *args, **kwargs: None
    )
    results = pd.read_csv(tmp_cfg.paths.metrics_dir / "ablation_results.csv")
    assert set(results["variant"]) == {"original_only", "original_plus_5_engineered"}
    assert set(results["fold"]) == {0, 1}
    assert (results["decision_basis"] == "train_cv_only_never_test").all()
    engineered = results[results["variant"] == "original_plus_5_engineered"]
    assert (engineered["delta_vs_original"].notna()).all()
    assert summary["decision_basis"] == "train_cv_only_never_test"
    assert summary["variants"]["original_only"]["folds"] == 2
    assert summary["mean_delta_engineered_minus_original"] == pytest.approx(
        engineered["delta_vs_original"].mean(), abs=1e-12
    )
    # The original-only variant does not embed team engineered threshold metadata.
    assert results.loc[results["variant"] == "original_only", "low_income_threshold"].isna().all()
    assert results.loc[results["variant"] == "original_plus_5_engineered", "low_income_threshold"].notna().all()


def test_run_modeling_loads_written_manifest_and_keeps_policy_consistent(
    spark, tmp_path, cfg, monkeypatch
):
    tmp_cfg = replace(
        _tmp_cfg(cfg, tmp_path),
        input=replace(cfg.input, feature_source="raw", vector_col=None),
    )
    ensure_output_dirs(tmp_cfg)
    dummy = spark.range(8)
    split_frames = {"train": dummy, "validation": dummy, "test": dummy}
    inputs = training.FeatureInputs(
        df=dummy,
        id_col=tmp_cfg.data.id_col,
        label_col=tmp_cfg.data.label_col,
        numeric_cols=("Age",),
        categorical_cols=(),
        source="raw",
    )
    fingerprint = cv_fingerprint(tmp_cfg)["fingerprint"]

    class _DummyClassifier:
        pass

    class _DummyPipeline:
        stages = [_DummyClassifier()]

    monkeypatch.setattr(training, "load_splits", lambda cfg, spark: split_frames)
    monkeypatch.setattr(training, "_feature_inputs_for_modeling", lambda *args, **kwargs: inputs)
    monkeypatch.setattr(
        training,
        "run_model_comparison",
        lambda *args, **kwargs: {
            "model": "lr",
            "display_name": "Logistic Regression",
            "cv_pr_auc": 0.25,
            "params": {"regParam": 0.0},
            "cv_fingerprint": fingerprint,
        },
    )
    monkeypatch.setattr(
        training,
        "select_weight_multiplier",
        lambda *args, **kwargs: {
            "model": _DummyPipeline(),
            "multiplier": 1.0,
            "weights": {"counts": {"0.0": 4, "1.0": 4}},
            "val_pr_auc": 0.3,
        },
    )
    monkeypatch.setattr(
        training,
        "tune_threshold",
        lambda *args, **kwargs: (
            {
                "primary_threshold": 0.5,
                "primary_policy": "test-policy",
                "recall_floor": 0.6,
                "cost_fn": 5.0,
                "cost_fp": 1.0,
                "primary_policy_feasible": True,
            },
            None,
            {"a": 1.0, "b": 0.0},
            {"mismatches": 0},
        ),
    )
    monkeypatch.setattr(training, "save_selected_model", lambda *args, **kwargs: {"path": "dummy"})
    monkeypatch.setattr(
        training,
        "evaluate_holdout",
        lambda *args, **kwargs: {
            "metrics": {"pr_auc": 0.2, "roc_auc": 0.7, "f1": 0.4, "recall": 0.6, "precision": 0.3},
            "assumptions": {"metric_suite": {}},
        },
    )

    summary = training.run_modeling(tmp_cfg, spark, log=lambda *a, **k: None)
    manifest = json.loads(
        (tmp_cfg.paths.models_dir / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    policy = json.loads((tmp_cfg.paths.models_dir / "policy.json").read_text(encoding="utf-8"))
    assert manifest["artifact_fingerprint"]
    assert manifest["artifact_fingerprint"] == policy["artifact_fingerprint"]
    assert manifest["artifact_fingerprint"] == summary["artifact_fingerprint"]
    assert manifest["policy_sha256"] == training.policy_body_sha256(policy)
    assert summary["policy_version"] == decision_policy.POLICY_VERSION
    assert summary["train_validation_refit"] is False
