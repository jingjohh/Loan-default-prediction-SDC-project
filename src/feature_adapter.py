"""Task-2 plug-in adapter.

The merged Task-1/2 work ships feature engineering as Spark pipeline stages
(``src.features.build_full_stages``) whose final stage produces the ``features``
vector. This module is the single place that decides where model features come
from:

* ``team_pipeline`` (default) - the merged team stages are prepended to our
  classifier and fitted inside our own cross-validation (leak-free).
* ``raw`` - raw cleaned columns go through our own preprocessing.
* ``artifact`` - an external Parquet artifact with named columns and/or a
  pre-assembled vector column is consumed directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType, StringType

from .config import AppConfig


class FeatureError(RuntimeError):
    """Raised when the feature input does not satisfy the modeling contract."""


@dataclass(frozen=True)
class FeatureInputs:
    df: DataFrame
    id_col: str
    label_col: str
    numeric_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    source: str
    vector_col: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def feature_cols(self) -> tuple[str, ...]:
        return self.numeric_cols + self.categorical_cols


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

    stats: dict[str, object] = {"source": inputs.source, "n_features": len(inputs.feature_cols)}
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
    if errors:
        raise FeatureError("; ".join(errors))
    return stats


_DENIED_ARTIFACT_TOKENS = (
    "prediction",
    "probability",
    "probab",
    "rawprediction",
    "class_weight",
    "threshold",
    "policy_version",
    "model_version",
    "artifact_fingerprint",
)
_DENIED_ARTIFACT_NAMES = frozenset({"default", "target", "label", "weight", "weights", "actual", "outcome"})


def _is_denied_artifact_column(name: str) -> bool:
    lowered = name.strip().lower()
    if lowered in _DENIED_ARTIFACT_NAMES:
        return True
    if lowered.startswith("weight") or lowered.endswith("_weight"):
        return True
    return any(token in lowered for token in _DENIED_ARTIFACT_TOKENS)


def resolved_feature_metadata(inputs: FeatureInputs) -> dict[str, object]:
    """Resolved feature list persisted in split_summary.json for reproducibility."""
    payload: dict[str, object] = {
        "source": inputs.source,
        "numeric_cols": list(inputs.numeric_cols),
        "categorical_cols": list(inputs.categorical_cols),
        "vector_col": inputs.vector_col,
    }
    artifact = inputs.metadata.get("artifact")
    if isinstance(artifact, dict):
        payload["artifact"] = dict(artifact)
    return payload


def load_feature_inputs(spark, cfg: AppConfig, df: DataFrame | None = None) -> FeatureInputs:
    """Resolve the feature columns for the configured source and validate them."""
    id_col, label_col = cfg.data.id_col, cfg.data.label_col
    source = cfg.input.feature_source
    artifact_meta: dict[str, object] | None = None

    if source == "artifact":
        from .artifact_bundle import file_sha256

        path = cfg.input.artifact_path
        if not path.exists():
            raise FileNotFoundError(
                f"Task-2 artifact not found at {path}; set input.feature_source to 'team_pipeline' or 'raw'"
            )
        frame = spark.read.parquet(str(path))
        numeric = [c for c in cfg.data.numeric_cols if c in frame.columns]
        categorical = [c for c in cfg.data.categorical_cols if c in frame.columns]
        excluded = {id_col, label_col, cfg.input.vector_col}
        for field_spec in frame.schema.fields:
            name = field_spec.name
            if name in excluded or name in numeric or name in categorical:
                continue
            if _is_denied_artifact_column(name):
                raise FeatureError(
                    f"artifact column {name!r} looks like a label/target proxy, prediction, "
                    "weight or threshold column and cannot be used as a model feature"
                )
            if isinstance(field_spec.dataType, NumericType):
                numeric.append(name)
            elif isinstance(field_spec.dataType, StringType):
                categorical.append(name)
        vector_col = cfg.input.vector_col
        artifact_meta = {
            "path": str(path),
            "sha256": file_sha256(path),
            "numeric_cols": list(numeric),
            "categorical_cols": list(categorical),
            "vector_col": vector_col,
        }
    else:
        if df is None:
            path = cfg.paths.processed_dir / "loan_clean.parquet"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found; run the cleaning stage first")
            frame = spark.read.parquet(str(path))
        else:
            frame = df
        numeric = list(cfg.data.numeric_cols)
        categorical = list(cfg.data.categorical_cols)
        vector_col = None

    frame = frame.withColumn(label_col, F.col(label_col).cast("double"))
    inputs = FeatureInputs(
        df=frame,
        id_col=id_col,
        label_col=label_col,
        numeric_cols=tuple(numeric),
        categorical_cols=tuple(categorical),
        source=source,
        vector_col=vector_col,
    )
    if artifact_meta is not None:
        inputs.metadata["artifact"] = artifact_meta
    inputs.metadata["validation"] = validate_feature_inputs(inputs)
    return inputs


def build_team_stages(cfg: AppConfig, train_df: DataFrame) -> tuple[list, dict[str, object]]:
    """Build the merged Task-2 feature + preprocessing stages (train-derived threshold)."""
    from .features import ENGINEERED_COLS, build_full_stages, compute_low_income_threshold

    threshold = compute_low_income_threshold(train_df, quantile=cfg.features.low_income_quantile)
    stages = build_full_stages(threshold)
    return stages, {
        "low_income_threshold": threshold,
        "low_income_quantile": cfg.features.low_income_quantile,
        "engineered_cols": list(ENGINEERED_COLS),
        "n_stages": len(stages),
    }
