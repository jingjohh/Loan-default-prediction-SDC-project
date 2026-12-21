# Engineered features, written as one SQLTransformer so batch and streaming share the logic.

from pyspark.ml.feature import SQLTransformer

from src.preprocessing import build_preprocess_stages
from src.schema import NUMERIC_COLS

# New numeric columns, added to NUMERIC_COLS before imputing and scaling
ENGINEERED_COLS = [
    "loan_to_income",
    "monthly_payment_ratio",
    "low_income_flag",
    "employment_ratio",
    "existing_debt",
]

# About the lowest income quintile seen in the EDA
LOW_INCOME_THRESHOLD = 42000


def build_feature_stages() -> list:
    # Guards return NULL instead of dividing by zero; the Imputer fills NULLs later.
    # LoanTerm is in months, so the payment uses the standard amortization formula.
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
             WHEN Income < {LOW_INCOME_THRESHOLD} THEN 1.0 ELSE 0.0 END AS low_income_flag,
        CASE WHEN Age > 0 THEN MonthsEmployed / (Age * 12.0) END AS employment_ratio,
        DTIRatio * Income AS existing_debt
    FROM __THIS__
    """
    return [SQLTransformer(statement=statement)]


def build_full_stages() -> list:
    # Feature stages first, then preprocessing over the original and new numeric columns
    return build_feature_stages() + build_preprocess_stages(
        numeric_cols=NUMERIC_COLS + ENGINEERED_COLS
    )
