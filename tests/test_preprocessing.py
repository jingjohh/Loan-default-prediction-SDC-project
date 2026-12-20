"""Tests for the cleaning pipeline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.preprocessing import (
    MissingDataError,
    canonical_vocabulary,
    clean,
    clean_text,
    content_sha256,
    deduplicate,
    load_processed,
    load_raw,
    normalize,
    run_cleaning,
    sanitize,
)


@pytest.fixture
def cfg():
    return load_config()


def test_clean_text_normalizes_whitespace_and_apostrophes():
    assert clean_text("  Master\u2019s   degree ") == "Master's degree"
    assert clean_text(None) is None
    assert clean_text(3) == 3


def test_canonical_vocabulary_maps_case_insensitively():
    vocabulary = canonical_vocabulary(frozenset({"Yes", "No"}))
    assert vocabulary["yes"] == "Yes"
    assert vocabulary["no"] == "No"


def test_normalize_canonicalizes_categories_and_coerces_numeric(valid_loan_df):
    df = valid_loan_df.copy()
    df.loc[0, "HasMortgage"] = " yes "
    df.loc[1, "Education"] = "PHD"
    df["Age"] = df["Age"].astype(object)
    df.loc[2, "Age"] = "42"
    out = normalize(df)
    assert out.loc[0, "HasMortgage"] == "Yes"
    assert out.loc[1, "Education"] == "PhD"
    assert out.loc[2, "Age"] == 42


def test_sanitize_nulls_out_of_range(dirty_loan_df):
    sanitized, nulled = sanitize(normalize(dirty_loan_df))
    assert nulled.get("CreditScore") == 1
    assert nulled.get("LoanPurpose") == 1
    assert sanitized["CreditScore"].isna().sum() == 1


def test_deduplicate_removes_exact_and_id_duplicates(dirty_loan_df):
    out, stats = deduplicate(normalize(dirty_loan_df), "LoanID")
    assert stats["exact_rows_removed"] == 1
    assert stats["duplicate_ids_removed"] == 1
    assert out["LoanID"].is_unique
    assert 999_999 not in set(out["LoanAmount"])


def test_run_cleaning_end_to_end(dirty_loan_df, cfg):
    cleaned, report = run_cleaning(dirty_loan_df, cfg)

    assert len(cleaned) == 199
    assert cleaned["LoanID"].is_unique
    assert cleaned[cfg.data.label_col].isin([0, 1]).all()
    assert not cleaned.isna().any().any()

    imputation = {record["column"]: record for record in report["imputation"]}
    assert imputation["Income"]["indicator_added"] is False  # < 5% missing
    assert imputation["DTIRatio"]["indicator_added"] is True  # ~12.5% missing
    assert "DTIRatio__missing" in cleaned.columns

    assert report["target_rows_dropped"] == 1
    assert report["raw_contract"]["passed"] is False  # dirt was detected
    assert report["clean_contract"]["passed"] is True  # and fully resolved
    assert report["outliers"]["Income"]["zscore"] >= 1
    assert report["deduplication"]["exact_rows_removed"] == 1


def test_missing_above_high_threshold_raises(dirty_loan_df, cfg):
    df = dirty_loan_df.copy()
    df["EmploymentType"] = np.nan
    with pytest.raises(MissingDataError, match="refusing to impute"):
        run_cleaning(df, cfg)


def test_run_cleaning_is_deterministic(dirty_loan_df, cfg):
    first, report_first = run_cleaning(dirty_loan_df, cfg)
    second, report_second = run_cleaning(dirty_loan_df, cfg)
    assert content_sha256(first) == content_sha256(second)
    assert report_first == report_second


def test_content_hash_changes_with_data(valid_loan_df):
    before = content_sha256(valid_loan_df)
    changed = valid_loan_df.copy()
    changed.loc[0, "Age"] += 1
    assert content_sha256(changed) != before


def test_clean_writes_parquet_and_manifest(tmp_path, dirty_loan_df, cfg):
    raw_csv = tmp_path / "raw.csv"
    dirty_loan_df.to_csv(raw_csv, index=False)
    test_cfg = replace(
        cfg,
        paths=replace(cfg.paths, raw_csv=raw_csv, processed_dir=tmp_path / "processed"),
    )

    result = clean(test_cfg)

    assert Path(result["parquet"]).exists()
    manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
    assert manifest["output"]["rows"] == 199
    assert manifest["source"]["sha256"]
    assert manifest["report"]["clean_contract"]["passed"] is True
    assert manifest["versions"]["pandas"]

    processed = load_processed(test_cfg)
    assert len(processed) == 199
    assert processed["LoanID"].is_unique


def test_load_raw_missing_file_raises(tmp_path, cfg):
    missing_cfg = replace(cfg, paths=replace(cfg.paths, raw_csv=tmp_path / "nope.csv"))
    with pytest.raises(FileNotFoundError, match="raw dataset not found"):
        load_raw(missing_cfg)


def test_load_processed_missing_file_raises(tmp_path, cfg):
    missing_cfg = replace(cfg, paths=replace(cfg.paths, processed_dir=tmp_path))
    with pytest.raises(FileNotFoundError, match="run `python -m src.run_pipeline clean`"):
        load_processed(missing_cfg)
