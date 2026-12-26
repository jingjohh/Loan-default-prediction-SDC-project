"""Stratified train / validation / test split in Spark.

Rows are ranked inside each class by a deterministic key (a seeded hash of the
identifier when available, otherwise ``rand(seed)``), so class ratios are
preserved to the row and the result is reproducible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .config import AppConfig


@dataclass(frozen=True)
class SplitResult:
    train: DataFrame
    validation: DataFrame
    test: DataFrame
    summary: dict[str, object]


def _check_fractions(fractions: dict[str, float]) -> None:
    if set(fractions) != {"train", "validation", "test"}:
        raise ValueError("fractions must have exactly train/validation/test keys")
    if any(value <= 0 or value >= 1 for value in fractions.values()):
        raise ValueError("each fraction must be in (0, 1)")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1.0")


def stratified_split(
    df: DataFrame,
    label_col: str,
    fractions: dict[str, float],
    seed: int,
    key_col: str | None = None,
) -> SplitResult:
    """Split ``df`` into stratified train/validation/test frames."""
    _check_fractions(fractions)
    train_bound = fractions["train"]
    validation_bound = fractions["train"] + fractions["validation"]

    if key_col is not None:
        order = F.xxhash64(F.col(key_col), F.lit(seed))
    else:
        order = F.rand(seed)

    ranked = df.withColumn(
        "_rank",
        F.row_number().over(
            Window.partitionBy(F.col(label_col)).orderBy(order)
        ),
    ).withColumn(
        "_count",
        F.count("*").over(Window.partitionBy(F.col(label_col))),
    )
    ranked = ranked.withColumn("_position", (F.col("_rank") - 1) / F.col("_count"))

    frames = {
        "train": ranked.filter(F.col("_position") < F.lit(train_bound)),
        "validation": ranked.filter(
            (F.col("_position") >= F.lit(train_bound)) & (F.col("_position") < F.lit(validation_bound))
        ),
        "test": ranked.filter(F.col("_position") >= F.lit(validation_bound)),
    }
    frames = {name: frame.drop("_rank", "_count", "_position") for name, frame in frames.items()}

    summary: dict[str, object] = {"fractions": fractions, "seed": seed, "key_col": key_col, "parts": {}}
    for name, frame in frames.items():
        counts = frame.groupBy(label_col).count().toPandas().set_index(label_col)["count"].to_dict()
        total = int(sum(counts.values()))
        defaults = int(counts.get(1, 0))
        summary["parts"][name] = {
            "rows": total,
            "defaults": defaults,
            "default_rate": round(defaults / total, 6) if total else None,
            "counts_by_label": {str(k): int(v) for k, v in sorted(counts.items())},
        }
    summary["total_rows"] = int(sum(part["rows"] for part in summary["parts"].values()))  # type: ignore[index]

    return SplitResult(train=frames["train"], validation=frames["validation"], test=frames["test"], summary=summary)


def split_and_save(cfg: AppConfig, spark) -> dict[str, object]:
    """Split the cleaned raw dataset and persist train/validation/test Parquet.

    The splits carry the raw cleaned columns only: feature engineering now lives
    inside the ML pipeline (the merged Task-2 stages or our own preprocessing),
    so it is fitted per fold instead of being materialized here.
    """
    source = cfg.paths.processed_dir / "loan_clean.parquet"
    if cfg.input.feature_source == "artifact":
        from .feature_adapter import load_feature_inputs, resolved_feature_metadata

        inputs = load_feature_inputs(spark, cfg)
        df = inputs.df
        feature_metadata = resolved_feature_metadata(inputs)
    else:
        if not source.exists():
            raise FileNotFoundError(f"{source} not found; run the cleaning stage first")
        df = spark.read.parquet(str(source))
        feature_metadata = {
            "source": cfg.input.feature_source,
            "numeric_cols": list(cfg.data.numeric_cols),
            "categorical_cols": list(cfg.data.categorical_cols),
            "vector_col": None,
        }
    result = stratified_split(
        df,
        label_col=cfg.data.label_col,
        fractions={"train": cfg.split.train, "validation": cfg.split.validation, "test": cfg.split.test},
        seed=cfg.seed,
        key_col=cfg.data.id_col,
    )
    result.summary["features"] = feature_metadata

    split_dir = cfg.paths.processed_dir / "splits"
    for name, frame in (("train", result.train), ("validation", result.validation), ("test", result.test)):
        frame.write.mode("overwrite").parquet(str(split_dir / name))
    (split_dir / "split_summary.json").write_text(json.dumps(result.summary, indent=2, default=str), encoding="utf-8")
    return {"split_dir": str(split_dir), "summary": result.summary}


def load_splits(cfg: AppConfig, spark) -> dict[str, DataFrame]:
    split_dir = cfg.paths.processed_dir / "splits"
    missing = [name for name in ("train", "validation", "test") if not (split_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing splits {missing} in {split_dir}; run `python -m src.run_pipeline split` first")
    return {name: spark.read.parquet(str(split_dir / name)) for name in ("train", "validation", "test")}
