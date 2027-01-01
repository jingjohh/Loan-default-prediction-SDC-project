"""Spark session helpers shared by splitting, features and training."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from .config import AppConfig, SparkSettings, load_spark_config


def build_spark(
    cfg: AppConfig | None = None,
    settings: SparkSettings | None = None,
    app_name: str = "loan-default",
) -> SparkSession:
    """Create (or reuse) a local Spark session with the project settings."""
    if settings is None:
        settings = load_spark_config()

    # Spark workers must use the venv interpreter on Windows.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (
        SparkSession.builder.master(settings.master)
        .appName(app_name)
        .config("spark.driver.memory", settings.driver_memory)
        .config("spark.sql.shuffle.partitions", str(settings.shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
    )
    if cfg is not None:
        builder = builder.config("spark.app.name", f"{app_name}-{Path(cfg.config_path).stem}")

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def stop_spark(spark: SparkSession) -> None:
    spark.stop()
