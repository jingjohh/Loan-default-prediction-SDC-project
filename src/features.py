"""Feature preparation for modeling.

Two responsibilities:

1. Model-side derived features (the brief explicitly names debt-to-income,
   payment and borrower-demographic signals). They are generic and live here so
   they can be switched off when Task-2 artifacts already contain features.
2. The Task-2 adapter: read either the cleaned raw dataset or the published
   feature-engineering artifact (named columns or a pre-assembled vector) and
   return a validated :class:`FeatureInputs` object consumed by the model zoo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType, StringType

from .config import AppConfig

DERIVED_NUMERIC_COLS: tuple[str, ...] = (
    "LoanToIncome",
    "IncomePerCreditLine",
    "EmploymentStability",
    "MonthlyPayment",
    "DebtBurden",
)
DERIVED_CATEGORICAL_COLS: tuple[str, ...] = ("CreditScoreBand", "HasDependentsOrMortgage")


class FeatureError(RuntimeError):
    """Raised when the feature input does not satisfy the modeling contract."""


@dataclass(frozen=True)
class FeatureInputs:
    df: DataFrame
    id_col: str
    label_col: str
    numeric_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    mode: str
    vector_col: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def feature_cols(self) -> tuple[str, ...]:
        return self.numeric_cols + self.categorical_cols


def add_derived_features(df: DataFrame) -> DataFrame:
    """Add payment, leverage and stability features used by the model zoo."""
    rate = F.col("InterestRate") / F.lit(1200.0)
    payment = F.when(
        rate == 0, F.col("LoanAmount") / F.col("LoanTerm")
    ).otherwise(
        F.col("LoanAmount") * rate / (F.lit(1.0) - F.pow(F.lit(1.0) + rate, -F.col("LoanTerm")))
    )
    return (
        df.withColumn("LoanToIncome", F.col("LoanAmount") / F.col("Income"))
        .withColumn("IncomePerCreditLine", F.col("Income") / F.col("NumCreditLines"))
        .withColumn("EmploymentStability", F.col("MonthsEmployed") / (F.col("Age") * F.lit(12)))
        .withColumn("MonthlyPayment", payment)
        .withColumn("DebtBurden", F.col("DTIRatio") * payment)
        .withColumn(
            "CreditScoreBand",
            F.when(F.col("CreditScore") < 580, "Poor")
            .when(F.col("CreditScore") < 670, "Fair")
            .when(F.col("CreditScore") < 740, "Good")
            .when(F.col("CreditScore") < 800, "VeryGood")
            .otherwise("Excellent"),
        )
        .withColumn(
            "HasDependentsOrMortgage",
            F.when(
                (F.col("HasDependents") == "Yes") | (F.col("HasMortgage") == "Yes"), "Yes"
            ).otherwise("No"),
        )
    )


def validate_feature_inputs(inputs: FeatureInputs) -> dict[str, object]:
    """Check identifiers, label and feature columns before any model is fitted."""
    df = inputs.df
    columns = set(df.columns)
    errors: list[str] = []
    if inputs.id_col not in columns:
        errors.append(f"missing id column {inputs.id_col!r}")
    if inputs.label_col not in columns:
        errors.append(f"missing label column {inputs.label_col!r}")
    if inputs.vector_col and inputs.vector_col not in columns:
        errors.append(f"missing vector column {inputs.vector_col!r}")
    missing_features = [c for c in inputs.feature_cols if c not in columns]
    if missing_features:
        errors.append(f"missing feature columns {missing_features}")

    stats: dict[str, object] = {"mode": inputs.mode, "n_features": len(inputs.feature_cols)}
    if not errors:
        row = df.select(
            F.count("*").alias("rows"),
            F.countDistinct(F.col(inputs.id_col)).alias("distinct_ids"),
            F.sum(F.when(F.col(inputs.label_col).isNull(), 1).otherwise(0)).alias("null_labels"),
            F.sum(F.when(~F.col(inputs.label_col).isin(0.0, 1.0), 1).otherwise(0)).alias("bad_labels"),
        ).first()
        stats.update(
            {
                "rows": int(row["rows"]),
                "distinct_ids": int(row["distinct_ids"]),
                "null_labels": int(row["null_labels"] or 0),
                "bad_labels": int(row["bad_labels"] or 0),
            }
        )
        if stats["distinct_ids"] != stats["rows"]:
            errors.append(f"{stats['rows']} rows but only {stats['distinct_ids']} distinct identifiers")
        if stats["null_labels"]:
            errors.append(f"{stats['null_labels']} null labels")
        if stats["bad_labels"]:
            errors.append(f"{stats['bad_labels']} labels outside {{0, 1}}")
        for column in inputs.feature_cols:
            nulls = df.filter(F.col(column).isNull()).count()
            if nulls:
                errors.append(f"feature {column!r} has {nulls} null values")
    if errors:
        raise FeatureError("; ".join(errors))
    return stats


def load_feature_inputs(spark, cfg: AppConfig) -> FeatureInputs:
    """Load raw or Task-2 artifact features according to ``cfg.input``."""
    id_col, label_col = cfg.data.id_col, cfg.data.label_col

    if cfg.input.mode == "raw":
        path = cfg.paths.processed_dir / "loan_clean.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the cleaning stage first")
        df = spark.read.parquet(str(path))
        numeric = list(cfg.data.numeric_cols)
        categorical = list(cfg.data.categorical_cols)
        vector_col = None
        if cfg.features.derived:
            df = add_derived_features(df)
            numeric += list(DERIVED_NUMERIC_COLS)
            categorical += list(DERIVED_CATEGORICAL_COLS)
        metadata: dict[str, object] = {"source": str(path), "derived": cfg.features.derived}
    else:
        path = cfg.input.artifact_path
        if not path.exists():
            raise FileNotFoundError(
                f"Task-2 artifact not found at {path}; switch input.mode back to 'raw' or publish the artifact"
            )
        df = spark.read.parquet(str(path))
        numeric = [c for c in cfg.data.numeric_cols if c in df.columns]
        categorical = [c for c in cfg.data.categorical_cols if c in df.columns]
        vector_col = cfg.input.vector_col
        excluded = {id_col, label_col, vector_col}
        for field_spec in df.schema.fields:
            name = field_spec.name
            if name in excluded or name in numeric or name in categorical:
                continue
            if isinstance(field_spec.dataType, NumericType):
                numeric.append(name)
            elif isinstance(field_spec.dataType, StringType):
                categorical.append(name)
        metadata = {"source": str(path), "derived": False, "vector_col": vector_col}

    df = df.withColumn(label_col, F.col(label_col).cast("double"))
    inputs = FeatureInputs(
        df=df,
        id_col=id_col,
        label_col=label_col,
        numeric_cols=tuple(numeric),
        categorical_cols=tuple(categorical),
        mode=cfg.input.mode,
        vector_col=vector_col,
        metadata=metadata,
    )
    inputs.metadata["validation"] = validate_feature_inputs(inputs)  # type: ignore[index]
    return inputs
