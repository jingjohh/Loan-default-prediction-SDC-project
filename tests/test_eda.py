"""Tests for the EDA statistics helpers (no Spark required)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import eda


def _frame(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "Age": 40 + 10 * signal,
            "Income": rng.uniform(20_000, 120_000, n),
            "Default": (signal + rng.normal(scale=0.5, size=n) > 0).astype(int),
            "Education": rng.choice(["PhD", "Master's"], n),
            "LoanID": [f"L{i:05d}" for i in range(n)],
        }
    )
    return frame


def test_wilson_ci_properties():
    low, high = eda.wilson_ci(0, 10)
    assert low == 0.0
    assert 0.0 < high < 0.4
    low, high = eda.wilson_ci(5, 10)
    assert 0.2 < low < 0.5 < high < 0.8
    assert all(np.isnan(eda.wilson_ci(1, 0)))


def test_bootstrap_default_rate_brackets_estimate():
    y = _frame()["Default"]
    result = eda.bootstrap_default_rate(y, iters=100, seed=42)
    assert result["ci_low"] <= result["rate"] <= result["ci_high"]
    assert result["iterations"] == 100


def test_cramers_v_ranges():
    frame = _frame()
    perfect = eda.cramers_v(pd.Series(["a", "a", "b", "b"]), pd.Series(["x", "x", "y", "y"]))
    assert perfect == pytest.approx(1.0, abs=1e-6)
    assert 0 <= eda.cramers_v(frame["Education"], frame["Default"]) <= 1


def test_numeric_association_detects_signal():
    frame = _frame()
    table = eda.numeric_association(frame, ("Age", "Income"), "Default")
    assert list(table["feature"])[0] == "Age"  # strongest first
    assert table.set_index("feature").loc["Age", "point_biserial_r"] > 0.5
    assert {"mannwhitney_p", "cliffs_delta", "ks_p", "skewness"} <= set(table.columns)


def test_categorical_association_columns():
    frame = _frame()
    table = eda.categorical_association(frame, ("Education",), "Default")
    assert set(table.columns) >= {"feature", "chi2_p", "cramers_v", "min_level_count"}


def test_categorical_default_rates_cover_levels():
    frame = _frame()
    table = eda.categorical_default_rates(frame, ("Education",), "Default")
    assert table["n"].sum() == len(frame)
    assert (table["ci_low"] <= table["default_rate"]).all()
    assert (table["default_rate"] <= table["ci_high"]).all()


def test_mutual_information_shares():
    frame = _frame()
    table = eda.mutual_information(frame, ("Age", "Income", "Education"), "Default", seed=42)
    assert table["share_of_total"].sum() == pytest.approx(1.0)
    assert table["mutual_information"].iloc[0] >= table["mutual_information"].iloc[-1]


def test_loanid_leakage_buckets():
    frame = _frame()
    table = eda.loanid_leakage(frame, "LoanID", "Default", buckets=10)
    assert len(table) == 10
    assert table["n"].sum() == len(frame)


def test_pca_projection_shape():
    frame = _frame()
    projection, explained = eda.pca_projection(
        frame, ("Age", "Income"), ("Education",), "Default", sample_size=200, seed=42
    )
    assert list(projection.columns) == ["pc1", "pc2", "Default"]
    assert len(projection) == 200
    assert explained.sum() <= 1.0 + 1e-9


def test_profile_dataframe(cfg):
    profile = eda.profile_dataframe(_frame(), cfg)
    assert profile["shape"] == {"rows": 500, "columns": 5}
    assert profile["duplicate_rows"] == 0
    assert profile["target"]["column"] == "Default"
    assert profile["identifier"]["unique"] == 500
    assert any(entry["column_name"] == "Age" for entry in profile["duckdb_summary"])
