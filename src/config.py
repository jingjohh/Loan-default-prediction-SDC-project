"""Typed configuration loading for the loan-default pipeline.

YAML stays the single source of truth (``configs/base.yaml``); this module turns
it into frozen dataclasses so that stages receive an immutable, validated
config instead of raw dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    raw_csv: Path
    processed_dir: Path
    outputs_dir: Path
    figures_dir: Path
    tables_dir: Path
    metrics_dir: Path
    models_dir: Path


@dataclass(frozen=True)
class DataConfig:
    id_col: str
    label_col: str
    categorical_cols: tuple[str, ...]
    numeric_cols: tuple[str, ...]

    @property
    def feature_cols(self) -> tuple[str, ...]:
        return self.numeric_cols + self.categorical_cols


@dataclass(frozen=True)
class InputConfig:
    # Official modes: team_pipeline (default) and raw. "artifact" is experimental:
    # it accepts only an explicit feature allowlist, never label/target/vector/weight
    # columns, and preassembled-vector artifacts fail clearly at export time.
    feature_source: str  # team_pipeline | raw | artifact (experimental)
    artifact_path: Path
    vector_col: str | None  # set only for experimental preassembled-vector artifacts


@dataclass(frozen=True)
class CleaningConfig:
    # Missing feature values are fail-fast (no global imputation). The two
    # missing thresholds remain for backward compatibility/reporting only.
    missing_low_threshold: float
    missing_high_threshold: float
    iqr_k_soft: float
    iqr_k_extreme: float
    zscore_threshold: float
    # Outliers are reported, never clipped: these winsorize settings are unused.
    winsorize_lower_q: float
    winsorize_upper_q: float


@dataclass(frozen=True)
class SplitConfig:
    train: float
    validation: float
    test: float


@dataclass(frozen=True)
class EdaConfig:
    max_pairplot_features: int
    top_k_features: int
    bootstrap_iters: int
    rf_estimators: int
    pairplot_sample: int
    pca_sample: int
    kde_sample: int


@dataclass(frozen=True)
class FeaturesConfig:
    low_income_quantile: float


@dataclass(frozen=True)
class ModelingConfig:
    # Fold-local CV: each fold fits its own low-income threshold, preprocessing
    # and class weights on Train minus that fold. cv_parallelism stays 1 unless
    # a bounded benchmark justifies more.
    cv_folds: int
    cv_parallelism: int
    positive_weight_multipliers: tuple[float, ...]
    top_k_models: int
    recall_floor: float
    cost_fn: float
    cost_fp: float
    bootstrap_iters: int
    calibration_bins: int
    permutation_sample: int
    permutation_repeats: int


@dataclass(frozen=True)
class SparkSettings:
    master: str
    driver_memory: str
    shuffle_partitions: int


@dataclass(frozen=True)
class AppConfig:
    seed: int
    paths: PathsConfig
    data: DataConfig
    input: InputConfig
    cleaning: CleaningConfig
    split: SplitConfig
    eda: EdaConfig
    features: FeaturesConfig
    modeling: ModelingConfig
    config_path: Path


def _tuple_fields(raw: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: tuple(raw[k]) if k in keys else v for k, v in raw.items()}


def load_config(path: str | Path = "configs/base.yaml") -> AppConfig:
    """Load and validate the pipeline configuration.

    Relative paths are resolved against the repository root (the parent of the
    directory that contains the YAML file), so the pipeline behaves the same
    regardless of the caller's working directory.
    """
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent

    paths_raw = raw["paths"]
    paths = PathsConfig(
        **{
            key: (Path(value) if Path(value).is_absolute() else root / value)
            for key, value in paths_raw.items()
        }
    )

    data_raw = raw["data"]
    data = DataConfig(
        id_col=data_raw["id_col"],
        label_col=data_raw["label_col"],
        categorical_cols=tuple(data_raw["categorical_cols"]),
        numeric_cols=tuple(data_raw["numeric_cols"]),
    )

    split = SplitConfig(**raw["split"])
    if abs(split.train + split.validation + split.test - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1.0")

    input_raw = raw["input"]
    artifact_path = Path(input_raw["artifact_path"])
    if not artifact_path.is_absolute():
        artifact_path = root / artifact_path
    input_cfg = InputConfig(
        feature_source=str(input_raw["feature_source"]),
        artifact_path=artifact_path,
        vector_col=input_raw.get("vector_col"),
    )
    if input_cfg.feature_source not in ("team_pipeline", "raw", "artifact"):
        raise ValueError(
            f"input.feature_source must be 'team_pipeline', 'raw' or 'artifact', got {input_cfg.feature_source!r}"
        )

    return AppConfig(
        seed=int(raw["seed"]),
        paths=paths,
        data=data,
        input=input_cfg,
        cleaning=CleaningConfig(**raw["cleaning"]),
        split=split,
        eda=EdaConfig(**raw["eda"]),
        features=FeaturesConfig(**raw["features"]),
        modeling=ModelingConfig(
            **{
                **raw["modeling"],
                "positive_weight_multipliers": tuple(raw["modeling"]["positive_weight_multipliers"]),
            }
        ),
        config_path=config_path,
    )


def load_spark_config(path: str | Path = "configs/spark_local.yaml") -> SparkSettings:
    """Load Spark runtime settings (separate from pipeline settings)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SparkSettings(master=str(raw["master"]), driver_memory=str(raw["driver_memory"]), shuffle_partitions=int(raw["shuffle_partitions"]))


def ensure_output_dirs(cfg: AppConfig) -> None:
    """Create every directory the pipeline writes to."""
    for directory in (
        cfg.paths.processed_dir,
        cfg.paths.figures_dir,
        cfg.paths.tables_dir,
        cfg.paths.metrics_dir,
        cfg.paths.models_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
