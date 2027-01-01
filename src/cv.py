"""Deterministic stratified K-fold assignment for the outer training split.

The outer Train split is assigned once (per class, ordered by a seeded
`xxhash64` of the identifier) so every model/config sees the exact same folds
and fold-local preprocessing/weights can be fitted on `Train \\ fold_k` only.
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def assign_stratified_folds(
    df: DataFrame,
    label_col: str,
    num_folds: int,
    seed: int,
    key_col: str | None = None,
    fold_col: str = "_cv_fold",
) -> tuple[DataFrame, dict[str, Any]]:
    """Attach a deterministic stratified fold id (0..num_folds-1)."""
    if int(num_folds) < 2:
        raise ValueError("num_folds must be >= 2")
    num_folds = int(num_folds)
    counts_by_label = {
        float(row[label_col]): int(row["count"]) for row in df.groupBy(label_col).count().collect()
    }
    if 0.0 not in counts_by_label or 1.0 not in counts_by_label:
        raise ValueError(f"both classes are required for stratified folds, found {sorted(counts_by_label)}")
    if min(counts_by_label.values()) < num_folds:
        raise ValueError(
            f"not enough rows per class for {num_folds} folds: {counts_by_label}"
        )

    if key_col is not None:
        order = F.xxhash64(F.col(key_col), F.lit(seed))
    else:
        order = F.rand(seed)
    ranked = df.withColumn(
        "_cv_rank",
        F.row_number().over(Window.partitionBy(F.col(label_col)).orderBy(order)),
    )
    assigned = ranked.withColumn(
        fold_col,
        F.pmod(F.col("_cv_rank") - F.lit(1), F.lit(num_folds)),
    ).drop("_cv_rank")

    fold_rows = (
        assigned.groupBy(fold_col)
        .agg(
            F.count("*").alias("rows"),
            F.sum(F.when(F.col(label_col) == 1.0, 1).otherwise(0)).alias("defaults"),
            F.sum(F.when(F.col(label_col) == 0.0, 1).otherwise(0)).alias("non_defaults"),
        )
        .orderBy(fold_col)
        .collect()
    )
    folds = [
        {
            "fold": int(row[fold_col]),
            "rows": int(row["rows"]),
            "defaults": int(row["defaults"] or 0),
            "non_defaults": int(row["non_defaults"] or 0),
            "counts_by_label": {
                "0.0": int(row["non_defaults"] or 0),
                "1.0": int(row["defaults"] or 0),
            },
        }
        for row in fold_rows
    ]
    observed = [entry["fold"] for entry in folds]
    if observed != list(range(num_folds)):
        raise ValueError(f"fold assignment is incomplete: observed folds {observed}")

    summary = {
        "algorithm": "per-class seeded xxhash64 rank modulo num_folds",
        "num_folds": num_folds,
        "seed": int(seed),
        "key_col": key_col,
        "fold_col": fold_col,
        "rows": int(sum(entry["rows"] for entry in folds)),
        "defaults": int(sum(entry["defaults"] for entry in folds)),
        "folds": folds,
    }
    return assigned, summary


def fold_frames(
    df: DataFrame,
    fold_ids: list[int],
    fold_col: str = "_cv_fold",
):
    """Yield ``(fold, train_view, validation_view)`` with views excluding the fold."""
    for fold in fold_ids:
        validation = df.filter(F.col(fold_col) == F.lit(fold))
        train = df.filter(F.col(fold_col) != F.lit(fold))
        yield int(fold), train, validation
