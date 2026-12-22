"""Tests for the merged Task-2 feature engineering and our plug-in adapter."""

from __future__ import annotations

from dataclasses import replace

import pytest
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F

from src.feature_adapter import (
    FeatureError,
    FeatureInputs,
    build_team_stages,
    load_feature_inputs,
    validate_feature_inputs,
)
from src.features import (
    ENGINEERED_COLS,
    build_feature_stages,
    build_full_stages,
    compute_low_income_threshold,
)


# ---------------------------------------------------------------------------
# Merged Task-2 feature engineering (src/features.py)
# ---------------------------------------------------------------------------


def test_low_income_threshold_is_train_quantile(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df)
    threshold = compute_low_income_threshold(sdf, quantile=0.2)
    income = valid_loan_df["Income"]
    # Spark returns an exact data value; pandas interpolates, so compare within the bounds.
    assert income.quantile(0.2, interpolation="lower") <= threshold <= income.quantile(0.2, interpolation="higher")
    assert threshold in set(income)


def test_low_income_threshold_rejects_empty_income(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df).withColumn("Income", F.lit(None).cast("int"))
    with pytest.raises(ValueError, match="no valid values"):
        compute_low_income_threshold(sdf)


def test_build_feature_stages_rejects_non_finite():
    with pytest.raises(ValueError, match="finite"):
        build_feature_stages(float("nan"))


def test_engineered_features_are_computed_and_guarded(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df)
    threshold = compute_low_income_threshold(sdf)
    stage = build_feature_stages(threshold)[0]

    engineered = stage.transform(sdf)
    assert set(ENGINEERED_COLS) <= set(engineered.columns)
    assert engineered.filter(F.col("loan_to_income").isNull()).count() == 0

    zero_income = sdf.limit(1).withColumn("Income", F.lit(0))
    guarded = stage.transform(zero_income).first()
    assert guarded["loan_to_income"] is None
    assert guarded["monthly_payment_ratio"] is None


def test_full_stages_produce_a_feature_vector(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df)
    threshold = compute_low_income_threshold(sdf)
    model = Pipeline(stages=build_full_stages(threshold)).fit(sdf)
    out = model.transform(sdf)
    assert "features" in out.columns
    assert out.select("features").first()[0].size > len(ENGINEERED_COLS)
    assert out.filter(F.col("features").isNull()).count() == 0


# ---------------------------------------------------------------------------
# Our plug-in adapter (src/feature_adapter.py)
# ---------------------------------------------------------------------------


def test_load_feature_inputs_team_pipeline(tmp_path, spark, cfg, valid_loan_df):
    valid_loan_df.to_parquet(tmp_path / "loan_clean.parquet", index=False)
    test_cfg = replace(cfg, paths=replace(cfg.paths, processed_dir=tmp_path))

    inputs = load_feature_inputs(spark, test_cfg)

    assert inputs.source == "team_pipeline"
    assert inputs.vector_col is None
    assert set(inputs.numeric_cols) == set(cfg.data.numeric_cols)
    assert set(inputs.categorical_cols) == set(cfg.data.categorical_cols)
    assert inputs.metadata["validation"]["rows"] == len(valid_loan_df)


def test_build_team_stages_returns_stages_and_threshold(spark, cfg, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df)
    stages, metadata = build_team_stages(cfg, sdf)
    assert stages
    assert metadata["low_income_threshold"] > 0
    assert metadata["engineered_cols"] == list(ENGINEERED_COLS)


def test_artifact_adapter_picks_up_extra_columns(tmp_path, spark, cfg, valid_loan_df):
    artifact = valid_loan_df.assign(ExtraNumeric=1.5, ExtraCategory="A")
    artifact.to_parquet(tmp_path / "task2.parquet", index=False)
    test_cfg = replace(
        cfg,
        input=replace(cfg.input, feature_source="artifact", artifact_path=tmp_path / "task2.parquet", vector_col=None),
    )

    inputs = load_feature_inputs(spark, test_cfg)

    assert inputs.source == "artifact"
    assert "ExtraNumeric" in inputs.numeric_cols
    assert "ExtraCategory" in inputs.categorical_cols


def test_artifact_adapter_vector_mode(tmp_path, spark, cfg, valid_loan_df):
    sdf = VectorAssembler(inputCols=["Age", "Income"], outputCol="features_vec").transform(
        spark.createDataFrame(valid_loan_df)
    )
    sdf.write.mode("overwrite").parquet(str(tmp_path / "artifact_vec.parquet"))
    test_cfg = replace(
        cfg,
        input=replace(
            cfg.input, feature_source="artifact", artifact_path=tmp_path / "artifact_vec.parquet", vector_col="features_vec"
        ),
    )

    inputs = load_feature_inputs(spark, test_cfg)
    assert inputs.vector_col == "features_vec"


def test_artifact_missing_raises(tmp_path, spark, cfg):
    test_cfg = replace(
        cfg, input=replace(cfg.input, feature_source="artifact", artifact_path=tmp_path / "nope.parquet")
    )
    with pytest.raises(FileNotFoundError, match="Task-2 artifact not found"):
        load_feature_inputs(spark, test_cfg)


def _inputs(sdf, **overrides):
    defaults = dict(
        df=sdf,
        id_col="LoanID",
        label_col="Default",
        numeric_cols=("Age", "Income"),
        categorical_cols=("Education",),
        source="raw",
    )
    defaults.update(overrides)
    return FeatureInputs(**defaults)


def test_validation_rejects_bad_label(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df.assign(Default=2)).withColumn("Default", F.col("Default").cast("double"))
    with pytest.raises(FeatureError, match="labels outside"):
        validate_feature_inputs(_inputs(sdf))


def test_validation_rejects_duplicate_ids(spark, valid_loan_df):
    import pandas as pd

    sdf = spark.createDataFrame(pd.concat([valid_loan_df, valid_loan_df.iloc[[0]]], ignore_index=True))
    with pytest.raises(FeatureError, match="distinct identifiers"):
        validate_feature_inputs(_inputs(sdf))


def test_validation_rejects_missing_label(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df).drop("Default")
    with pytest.raises(FeatureError, match="missing label column"):
        validate_feature_inputs(_inputs(sdf))
