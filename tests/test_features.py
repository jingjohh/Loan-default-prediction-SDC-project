"""Tests for feature preparation and the Task-2 adapter."""

from __future__ import annotations

from dataclasses import replace

import pytest
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler

from src.features import (
    DERIVED_CATEGORICAL_COLS,
    DERIVED_NUMERIC_COLS,
    FeatureError,
    FeatureInputs,
    add_derived_features,
    load_feature_inputs,
    validate_feature_inputs,
)


def test_derived_features_are_mathematically_correct(spark, valid_loan_df):
    sdf = add_derived_features(spark.createDataFrame(valid_loan_df))
    row = (
        sdf.filter(F.col("LoanID") == "LOAN000000")
        .select(
            "Income", "LoanAmount", "NumCreditLines", "Age", "MonthsEmployed",
            "InterestRate", "LoanTerm", "DTIRatio",
            "LoanToIncome", "IncomePerCreditLine", "EmploymentStability",
            "MonthlyPayment", "DebtBurden", "CreditScoreBand",
        )
        .first()
    )
    assert row["LoanToIncome"] == pytest.approx(row["LoanAmount"] / row["Income"])
    assert row["IncomePerCreditLine"] == pytest.approx(row["Income"] / row["NumCreditLines"])
    assert row["EmploymentStability"] == pytest.approx(row["MonthsEmployed"] / (row["Age"] * 12))
    rate = row["InterestRate"] / 1200
    expected_payment = row["LoanAmount"] * rate / (1 - (1 + rate) ** (-row["LoanTerm"]))
    assert row["MonthlyPayment"] == pytest.approx(expected_payment, rel=1e-9)
    assert row["DebtBurden"] == pytest.approx(row["DTIRatio"] * expected_payment, rel=1e-9)


def test_credit_score_band_boundaries(spark):
    scores = [300, 579, 580, 669, 670, 739, 740, 799, 800, 850]
    df = spark.createDataFrame(
        [
            (
                score, 30, 50_000, 10_000, 2, 10, 5.0, 36, 0.5, "Yes", "No",
            )
            for score in scores
        ],
        "CreditScore int, Age int, Income int, LoanAmount int, NumCreditLines int, "
        "MonthsEmployed int, InterestRate double, LoanTerm int, DTIRatio double, "
        "HasDependents string, HasMortgage string",
    )
    bands = [row["CreditScoreBand"] for row in add_derived_features(df).select("CreditScoreBand").collect()]
    assert bands == ["Poor", "Poor", "Fair", "Fair", "Good", "Good", "VeryGood", "VeryGood", "Excellent", "Excellent"]


def test_load_raw_inputs(tmp_path, spark, cfg, valid_loan_df):
    valid_loan_df.to_parquet(tmp_path / "loan_clean.parquet", index=False)
    test_cfg = replace(cfg, paths=replace(cfg.paths, processed_dir=tmp_path))

    inputs = load_feature_inputs(spark, test_cfg)

    assert inputs.mode == "raw"
    assert inputs.vector_col is None
    assert set(DERIVED_NUMERIC_COLS) <= set(inputs.numeric_cols)
    assert set(DERIVED_CATEGORICAL_COLS) <= set(inputs.categorical_cols)
    assert inputs.metadata["validation"]["rows"] == len(valid_loan_df)


def test_artifact_adapter_picks_up_extra_columns(tmp_path, spark, cfg, valid_loan_df):
    artifact = valid_loan_df.assign(ExtraNumeric=1.5, ExtraCategory="A")
    artifact.to_parquet(tmp_path / "task2.parquet", index=False)
    test_cfg = replace(
        cfg,
        input=replace(cfg.input, mode="artifact", artifact_path=tmp_path / "task2.parquet", vector_col=None),
    )

    inputs = load_feature_inputs(spark, test_cfg)

    assert "ExtraNumeric" in inputs.numeric_cols
    assert "ExtraCategory" in inputs.categorical_cols
    assert inputs.metadata["derived"] is False


def test_artifact_adapter_vector_mode(tmp_path, spark, cfg, valid_loan_df):
    sdf = VectorAssembler(inputCols=["Age", "Income"], outputCol="features_vec").transform(
        spark.createDataFrame(valid_loan_df)
    )
    sdf.write.mode("overwrite").parquet(str(tmp_path / "artifact_vec.parquet"))
    test_cfg = replace(
        cfg,
        input=replace(
            cfg.input, mode="artifact", artifact_path=tmp_path / "artifact_vec.parquet", vector_col="features_vec"
        ),
    )

    inputs = load_feature_inputs(spark, test_cfg)
    assert inputs.vector_col == "features_vec"


def _inputs(sdf, **overrides):
    defaults = dict(
        df=sdf,
        id_col="LoanID",
        label_col="Default",
        numeric_cols=("Age", "Income"),
        categorical_cols=("Education",),
        mode="raw",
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


def test_validation_rejects_null_feature(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df).withColumn(
        "Age", F.when(F.col("LoanID") == "LOAN000000", F.lit(None)).otherwise(F.col("Age"))
    )
    with pytest.raises(FeatureError, match="null values"):
        validate_feature_inputs(_inputs(sdf))


def test_validation_rejects_missing_label(spark, valid_loan_df):
    sdf = spark.createDataFrame(valid_loan_df).drop("Default")
    with pytest.raises(FeatureError, match="missing label column"):
        validate_feature_inputs(_inputs(sdf))
