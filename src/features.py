# Engineered features, written as one SQLTransformer so batch and streaming share the logic.

import math

from pyspark.ml.feature import SQLTransformer
from pyspark.sql import DataFrame

from src.preprocessing import build_preprocess_stages
from src.schema import NUMERIC_COLS

# New numeric columns, added to NUMERIC_COLS before imputing and scaling
ENGINEERED_COLS = [
    "loan_to_income",
    "monthly_payment_ratio",
    "low_income_flag",
    "employment_ratio",
    "estimated_annual_debt_payment",
]

# Income quantile used as the "low income" cut: 0.2 = the lowest income quintile.
LOW_INCOME_QUANTILE = 0.2


def compute_low_income_threshold(
    train_df: DataFrame,
    quantile: float = LOW_INCOME_QUANTILE,
    relative_error: float = 0.0,
) -> float:
    # Learn the threshold from the TRAIN set only. Using the full dataset would let test rows
    # influence feature engineering (data leakage). Pass the result to build_feature_stages.
    # relative_error=0.0 gives the exact quantile, so the threshold is the same on every run.
    # Cheap for this dataset size; raise it (e.g. 0.001) only for much larger data.
    cuts = train_df.approxQuantile("Income", [quantile], relative_error)
    if not cuts or not math.isfinite(cuts[0]):
        raise ValueError("Cannot compute the low income threshold: Income has no valid values")
    return float(cuts[0])


def build_feature_stages(low_income_threshold: float) -> list:
    # low_income_threshold has no default on purpose: it must come from the train set
    # (see compute_low_income_threshold), so it is never a hard-coded or full-dataset value.
    # Once the Pipeline is saved, the value is stored in the SQLTransformer statement, so
    # streaming scores new loans with the same train-derived threshold.
    threshold = float(low_income_threshold)
    if not math.isfinite(threshold):
        raise ValueError(f"low_income_threshold must be a finite number, got {low_income_threshold}")

    # Guards return NULL instead of dividing by zero; the Imputer fills NULLs later.
    # LoanTerm is in months, so the payment uses the standard amortization formula.
    # Income is the annual income, so DTIRatio * Income is an estimate of the annual debt
    # payment (DTI is a payment-to-income ratio), not the outstanding debt balance.
    statement = f"""
    SELECT *,
        CASE WHEN Income > 0 THEN LoanAmount / Income END AS loan_to_income,
        CASE WHEN Income > 0 AND LoanTerm > 0 THEN
            (CASE WHEN InterestRate > 0
                  THEN LoanAmount * (InterestRate / 1200.0)
                       / (1 - POW(1 + InterestRate / 1200.0, -LoanTerm))
                  ELSE LoanAmount / LoanTerm END) / (Income / 12.0)
        END AS monthly_payment_ratio,
        CASE WHEN Income IS NULL THEN NULL
             WHEN Income < {threshold!r} THEN 1.0 ELSE 0.0 END AS low_income_flag,
        CASE WHEN Age > 0 THEN MonthsEmployed / (Age * 12.0) END AS employment_ratio,
        DTIRatio * Income AS estimated_annual_debt_payment
    FROM __THIS__
    """
    return [SQLTransformer(statement=statement)]


def build_full_stages(low_income_threshold: float) -> list:
    # Feature stages first, then preprocessing over the original and new numeric columns
    return build_feature_stages(low_income_threshold) + build_preprocess_stages(
        numeric_cols=NUMERIC_COLS + ENGINEERED_COLS
    )
