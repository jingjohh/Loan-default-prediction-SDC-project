"""Tests for the stratified Spark split."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.splitting import load_splits, split_and_save, stratified_split

FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
NAMES = ("train", "validation", "test")


def _ids(frame):
    return {row["LoanID"] for row in frame.select("LoanID").collect()}


def test_split_ratios_and_disjointness(spark, spark_loan_df):
    result = stratified_split(spark_loan_df, "Default", FRACTIONS, seed=42, key_col="LoanID")
    ids = {name: _ids(frame) for name, frame in (("train", result.train), ("validation", result.validation), ("test", result.test))}

    assert sum(len(v) for v in ids.values()) == 200
    assert not ids["train"] & ids["validation"]
    assert not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]

    parts = result.summary["parts"]
    for name, fraction in FRACTIONS.items():
        assert abs(parts[name]["rows"] / 200 - fraction) <= 0.01


def test_split_preserves_class_ratios(spark, spark_loan_df):
    result = stratified_split(spark_loan_df, "Default", FRACTIONS, seed=42, key_col="LoanID")
    totals = {int(row["Default"]): row["count"] for row in spark_loan_df.groupBy("Default").count().collect()}
    for name, frame in (("train", result.train), ("validation", result.validation), ("test", result.test)):
        counts = {int(row["Default"]): row["count"] for row in frame.groupBy("Default").count().collect()}
        fraction = FRACTIONS[name]
        for label, total in totals.items():
            assert abs(counts.get(label, 0) - total * fraction) <= 1.0


def test_split_is_deterministic(spark, spark_loan_df):
    first = stratified_split(spark_loan_df, "Default", FRACTIONS, seed=42, key_col="LoanID")
    second = stratified_split(spark_loan_df, "Default", FRACTIONS, seed=42, key_col="LoanID")
    assert _ids(first.train) == _ids(second.train)
    assert _ids(first.validation) == _ids(second.validation)
    assert _ids(first.test) == _ids(second.test)


def test_different_seed_changes_split(spark, spark_loan_df):
    first = stratified_split(spark_loan_df, "Default", FRACTIONS, seed=42, key_col="LoanID")
    second = stratified_split(spark_loan_df, "Default", FRACTIONS, seed=7, key_col="LoanID")
    assert _ids(first.train) != _ids(second.train)


def test_random_key_path_works(spark, spark_loan_df):
    result = stratified_split(spark_loan_df, "Default", FRACTIONS, seed=42)
    assert result.train.count() + result.validation.count() + result.test.count() == 200


def test_invalid_fractions_rejected(spark, spark_loan_df):
    with pytest.raises(ValueError, match="sum to 1.0"):
        stratified_split(spark_loan_df, "Default", {"train": 0.5, "validation": 0.2, "test": 0.2}, seed=42)
    with pytest.raises(ValueError, match="exactly train/validation/test"):
        stratified_split(spark_loan_df, "Default", {"train": 0.8, "test": 0.2}, seed=42)


def test_split_and_save_roundtrip(tmp_path, spark, cfg, valid_loan_df):
    valid_loan_df.to_parquet(tmp_path / "loan_clean.parquet", index=False)
    test_cfg = replace(cfg, paths=replace(cfg.paths, processed_dir=tmp_path))

    result = split_and_save(test_cfg, spark)
    assert result["summary"]["total_rows"] == len(valid_loan_df)

    splits = load_splits(test_cfg, spark)
    assert set(splits) == set(NAMES)
    assert sum(frame.count() for frame in splits.values()) == len(valid_loan_df)


def test_load_splits_missing_raises(tmp_path, spark, cfg):
    test_cfg = replace(cfg, paths=replace(cfg.paths, processed_dir=tmp_path))
    with pytest.raises(FileNotFoundError, match="run `python -m src.run_pipeline split`"):
        load_splits(test_cfg, spark)
