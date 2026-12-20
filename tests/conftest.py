"""Shared fixtures for the loan-default test-suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_loan_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A small, fully valid loan table with the real schema."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "LoanID": [f"LOAN{i:06d}" for i in range(n)],
            "Age": rng.integers(18, 70, n),
            "Income": rng.integers(15_000, 150_000, n),
            "LoanAmount": rng.integers(5_000, 250_000, n),
            "CreditScore": rng.integers(300, 850, n),
            "MonthsEmployed": rng.integers(0, 120, n),
            "NumCreditLines": rng.integers(1, 5, n),
            "InterestRate": np.round(rng.uniform(2, 25, n), 2),
            "LoanTerm": rng.choice([12, 24, 36, 48, 60], n),
            "DTIRatio": np.round(rng.uniform(0.1, 0.9, n), 2),
            "Education": rng.choice(["PhD", "Master's", "Bachelor's", "High School"], n),
            "EmploymentType": rng.choice(["Full-time", "Part-time", "Self-employed", "Unemployed"], n),
            "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n),
            "HasMortgage": rng.choice(["Yes", "No"], n),
            "HasDependents": rng.choice(["Yes", "No"], n),
            "LoanPurpose": rng.choice(["Home", "Auto", "Education", "Business", "Other"], n),
            "HasCoSigner": rng.choice(["Yes", "No"], n),
            "Default": rng.integers(0, 2, n),
        }
    )


@pytest.fixture
def valid_loan_df() -> pd.DataFrame:
    return make_loan_frame()


@pytest.fixture(scope="session")
def spark():
    """One local Spark session for the whole test-suite."""
    import os
    import sys
    from pathlib import Path

    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    # Hadoop's winutils must be visible to the JVM on Windows (same as scripts/activate.ps1).
    if os.name == "nt":
        if not os.environ.get("JAVA_HOME"):
            jdk_root = Path.home() / ".jdks"
            candidates = sorted(jdk_root.glob("jdk-17*"), reverse=True) if jdk_root.exists() else []
            if candidates:
                os.environ["JAVA_HOME"] = str(candidates[0])
                os.environ["PATH"] = str(candidates[0] / "bin") + os.pathsep + os.environ.get("PATH", "")
        hadoop_home = Path.home() / ".hadoop" / "hadoop-3.3.6"
        if hadoop_home.exists():
            os.environ.setdefault("HADOOP_HOME", str(hadoop_home))
            os.environ["PATH"] = str(hadoop_home / "bin") + os.pathsep + os.environ.get("PATH", "")

    session = (
        SparkSession.builder.master("local[2]")
        .appName("loan-default-tests")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def spark_loan_df(spark, valid_loan_df):
    return spark.createDataFrame(valid_loan_df)


@pytest.fixture
def cfg():
    from src.config import load_config

    return load_config()


@pytest.fixture
def dirty_loan_df() -> pd.DataFrame:
    """Valid frame with every kind of dirt injected exactly once.

    After cleaning this frame is expected to have 199 rows:
    200 unique LoanIDs (one exact duplicate and one same-ID duplicate are
    removed) and one row with a null target (dropped).
    """
    df = make_loan_frame()

    # Text dirt (case / whitespace).
    df.loc[0, "Education"] = "  phd "
    df.loc[1, "HasMortgage"] = "yes"

    # Broken numeric value -> needs an object column to hold it.
    df["Age"] = df["Age"].astype(object)
    df.loc[2, "Age"] = "not_a_number"

    # Domain violations.
    df.loc[3, "CreditScore"] = -5
    df.loc[4, "LoanPurpose"] = "Spaceship"

    # Missing values: one low (<5%) and one medium (~12.5%) column.
    df.loc[5, "Income"] = np.nan
    df.loc[6:30, "DTIRatio"] = np.nan

    # Invalid target -> row must be dropped.
    df.loc[31, "Default"] = np.nan

    # Extreme (but in-domain) outlier: must be reported, not removed.
    df.loc[32, "Income"] = 99_000_000

    # Duplicates: exact row + same LoanID with different payload.
    df = pd.concat([df, df.iloc[[7]]], ignore_index=True)
    df = pd.concat([df, df.iloc[[8]].assign(LoanAmount=999_999)], ignore_index=True)
    return df
