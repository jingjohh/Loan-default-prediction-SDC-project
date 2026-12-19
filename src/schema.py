# Explicit schema for the loan default dataset.

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

# Explicit schema, shared by the batch and streaming jobs.
LOAN_SCHEMA = StructType(
    [
        StructField("LoanID", StringType(), False),
        StructField("Age", IntegerType(), True),
        StructField("Income", IntegerType(), True),
        StructField("LoanAmount", IntegerType(), True),
        StructField("CreditScore", IntegerType(), True),
        StructField("MonthsEmployed", IntegerType(), True),
        StructField("NumCreditLines", IntegerType(), True),
        StructField("InterestRate", DoubleType(), True),
        StructField("LoanTerm", IntegerType(), True),
        StructField("DTIRatio", DoubleType(), True),
        StructField("Education", StringType(), True),
        StructField("EmploymentType", StringType(), True),
        StructField("MaritalStatus", StringType(), True),
        StructField("HasMortgage", StringType(), True),
        StructField("HasDependents", StringType(), True),
        StructField("LoanPurpose", StringType(), True),
        StructField("HasCoSigner", StringType(), True),
        StructField("Default", IntegerType(), True),
    ]
)

# Column groups, reused when building the ML pipeline.
ID_COL = "LoanID"  # identifier, not a feature
LABEL_COL = "Default"  # 1 = default, 0 = repaid

NUMERIC_COLS = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
]

CATEGORICAL_COLS = [
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "HasMortgage",
    "HasDependents",
    "LoanPurpose",
    "HasCoSigner",
]


def load_loans(spark: SparkSession, path: str) -> DataFrame:
    # Read the historical loan CSV using LOAN_SCHEMA.
    # FAILFAST: raise an error on rows that do not match the schema.
    return (
        spark.read.option("header", True)
        .option("mode", "FAILFAST")
        .schema(LOAN_SCHEMA)
        .csv(path)
    )


def check_schema_consistency() -> None:
    # Ensure the column groups match the schema.
    schema_cols = set(LOAN_SCHEMA.fieldNames())
    grouped = {ID_COL, LABEL_COL, *NUMERIC_COLS, *CATEGORICAL_COLS}
    assert schema_cols == grouped, f"Mismatched columns: {schema_cols ^ grouped}"


check_schema_consistency()
