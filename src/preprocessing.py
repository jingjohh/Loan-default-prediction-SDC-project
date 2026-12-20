# Cleaning and preprocessing stages shared by batch training and streaming.

from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame, functions as F

from src.schema import CATEGORICAL_COLS, ID_COL, NUMERIC_COLS


def clean_loans(df: DataFrame) -> DataFrame:
    # Row-level cleaning for historical data. Not a Pipeline stage, so streaming is unaffected.
    return df.dropDuplicates([ID_COL])


def split_train_test(df: DataFrame, train_pct: int = 80):
    # Deterministic split on a hash of LoanID: the same rows go to train on every machine and run.
    bucket = F.pmod(F.hash(F.col(ID_COL)), F.lit(100))
    return df.filter(bucket < train_pct), df.filter(bucket >= train_pct)


def build_preprocess_stages(numeric_cols=NUMERIC_COLS, categorical_cols=CATEGORICAL_COLS) -> list:
    # Numeric: impute -> assemble -> scale. Categorical: index -> one-hot. Then one feature vector.
    imputed = [f"{c}_imp" for c in numeric_cols]
    indexed = [f"{c}_idx" for c in categorical_cols]
    encoded = [f"{c}_ohe" for c in categorical_cols]

    return [
        # Median is robust to skew; it fills nulls and NaN
        Imputer(inputCols=list(numeric_cols), outputCols=imputed, strategy="median"),
        VectorAssembler(inputCols=imputed, outputCol="num_vec"),
        StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True),
        # "keep" maps nulls and unseen categories to an extra index instead of failing
        StringIndexer(
            inputCols=list(categorical_cols), outputCols=indexed, handleInvalid="keep"
        ),
        # The unknown index is the last category, so dropLast turns it into an all-zero vector
        OneHotEncoder(inputCols=indexed, outputCols=encoded, dropLast=True),
        VectorAssembler(inputCols=["num_scaled"] + encoded, outputCol="features"),
    ]
