"""Tests for the schema contract layer."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.contracts import (
    LOAN_CONTRACT,
    KIND_NUMERIC,
    ColumnSpec,
    SchemaContract,
    validate_contract,
)


def _rules(report):
    return {(v.column, v.rule) for v in report.errors}


def test_valid_frame_passes(valid_loan_df):
    report = validate_contract(valid_loan_df, LOAN_CONTRACT)
    assert report.passed, report.summary()


def test_missing_column_detected(valid_loan_df):
    report = validate_contract(valid_loan_df.drop(columns=["DTIRatio"]), LOAN_CONTRACT)
    assert not report.passed
    assert ("DTIRatio", "missing_column") in _rules(report)


def test_invalid_numeric_type_detected(dirty_loan_df):
    report = validate_contract(dirty_loan_df, LOAN_CONTRACT)
    assert ("Age", "dtype") in _rules(report)


def test_out_of_range_detected(dirty_loan_df):
    report = validate_contract(dirty_loan_df, LOAN_CONTRACT)
    assert ("CreditScore", "out_of_range") in _rules(report)


def test_unknown_category_detected(dirty_loan_df):
    report = validate_contract(dirty_loan_df, LOAN_CONTRACT)
    assert ("LoanPurpose", "unknown_category") in _rules(report)


def test_null_detected(dirty_loan_df):
    report = validate_contract(dirty_loan_df, LOAN_CONTRACT)
    assert ("Income", "null") in _rules(report)


def test_duplicate_id_detected(dirty_loan_df):
    report = validate_contract(dirty_loan_df, LOAN_CONTRACT)
    assert ("LoanID", "duplicate_id") in _rules(report)


def test_unknown_label_detected(valid_loan_df):
    df = valid_loan_df.copy()
    df.loc[0, "Default"] = 2
    report = validate_contract(df, LOAN_CONTRACT)
    assert ("Default", "unknown_value") in _rules(report)


def test_extra_column_is_warning_by_default(valid_loan_df):
    report = validate_contract(valid_loan_df.assign(engineered=1.0), LOAN_CONTRACT)
    assert report.passed
    assert any(v.rule == "extra_column" and v.severity == "warning" for v in report.warnings)


def test_extra_column_can_be_an_error(valid_loan_df):
    strict = SchemaContract(
        name="strict",
        columns=LOAN_CONTRACT.columns,
        id_col="LoanID",
        label_col="Default",
        allow_extra=False,
    )
    report = validate_contract(valid_loan_df.assign(engineered=1.0), strict)
    assert not report.passed
    assert ("engineered", "extra_column") in _rules(report)


def test_summary_is_json_friendly(valid_loan_df):
    summary = validate_contract(valid_loan_df, LOAN_CONTRACT).summary()
    json.dumps(summary)
    assert summary["passed"] is True
    assert summary["n_errors"] == 0


def test_invalid_column_kind_rejected():
    with pytest.raises(ValueError, match="unknown column kind"):
        ColumnSpec("bad", "not_a_kind")


def test_blank_id_detected(valid_loan_df):
    df = valid_loan_df.copy()
    df.loc[0, "LoanID"] = "   "
    report = validate_contract(df, LOAN_CONTRACT)
    assert not report.passed
    assert ("LoanID", "blank_id") in _rules(report)


def test_conflicting_duplicate_ids_are_reported(valid_loan_df):
    df = valid_loan_df.copy()
    df.loc[1, "LoanID"] = df.loc[0, "LoanID"]
    df.loc[1, "LoanAmount"] = df.loc[0, "LoanAmount"] + 10_000
    report = validate_contract(df, LOAN_CONTRACT)
    assert not report.passed
    assert ("LoanID", "duplicate_id") in _rules(report)


def test_out_of_vocabulary_loan_term_detected(valid_loan_df):
    df = valid_loan_df.copy()
    df.loc[0, "LoanTerm"] = 24
    df.loc[1, "LoanTerm"] = 30
    report = validate_contract(df, LOAN_CONTRACT)
    assert not report.passed
    assert ("LoanTerm", "unknown_value") in _rules(report)

