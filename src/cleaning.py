"""Cleaning pipeline for the loan dataset.

Stages (each one logged, never silent):

    load -> validate(raw) -> normalize -> sanitize -> deduplicate
         -> drop invalid target -> guarded imputation -> outlier report
         -> validate(clean) -> Parquet + manifest

The guards are deliberately conservative: a column with more than
``missing_high_threshold`` missing values fails the run instead of being
filled with synthetic values.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import AppConfig, CleaningConfig
from .contracts import (
    KIND_CATEGORICAL,
    KIND_ID,
    KIND_LABEL,
    KIND_NUMERIC,
    LOAN_CONTRACT,
    SchemaContract,
    validate_contract,
)

_APOSTROPHE_MAP = {"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u00a0": " "}


class CleaningError(RuntimeError):
    """Raised when the cleaned dataset cannot be made trustworthy."""


class MissingDataError(CleaningError):
    """Raised when a column is too empty to be imputed honestly."""


# ---------------------------------------------------------------------------
# Text / dtype normalization
# ---------------------------------------------------------------------------


def clean_text(value: Any) -> Any:
    """Trim, collapse whitespace and normalize apostrophes in a text value."""
    if not isinstance(value, str):
        return value
    text = value
    for bad, good in _APOSTROPHE_MAP.items():
        text = text.replace(bad, good)
    return " ".join(text.split())


def canonical_vocabulary(values: frozenset[str] | None) -> dict[str, str]:
    """Map case-folded spellings to the canonical vocabulary entry."""
    if not values:
        return {}
    return {clean_text(value).casefold(): value for value in values}


def normalize(df: pd.DataFrame, contract: SchemaContract = LOAN_CONTRACT) -> pd.DataFrame:
    """Standardize text, dtypes and category spelling before validation."""
    out = df.copy()
    for spec in contract.columns:
        if spec.name not in out.columns:
            continue
        series = out[spec.name]
        if spec.kind == KIND_ID:
            out[spec.name] = series.map(clean_text).astype("string")
        elif spec.kind == KIND_CATEGORICAL:
            vocabulary = canonical_vocabulary(spec.allowed_values)

            def canonicalize(value: Any, vocabulary: dict[str, str] = vocabulary) -> Any:
                value = clean_text(value)
                if not isinstance(value, str):
                    return value
                return vocabulary.get(value.casefold(), value)

            out[spec.name] = series.map(canonicalize).astype("string")
        elif spec.kind in (KIND_NUMERIC, KIND_LABEL):
            out[spec.name] = pd.to_numeric(series, errors="coerce")
    return out


def sanitize(df: pd.DataFrame, contract: SchemaContract = LOAN_CONTRACT) -> tuple[pd.DataFrame, dict[str, int]]:
    """Null out values that violate the contract's domain rules.

    Returns the sanitized frame and the number of values nulled per column.
    """
    out = df.copy()
    nulled: dict[str, int] = {}
    for spec in contract.columns:
        if spec.name not in out.columns:
            continue
        series = out[spec.name]
        mask = pd.Series(False, index=out.index)
        if spec.kind in (KIND_NUMERIC, KIND_LABEL):
            numeric = pd.to_numeric(series, errors="coerce")
            mask = numeric.notna()
            in_domain = pd.Series(True, index=out.index)
            if spec.min_value is not None:
                in_domain &= numeric >= spec.min_value
            if spec.max_value is not None:
                in_domain &= numeric <= spec.max_value
            if spec.allowed_numeric is not None:
                in_domain &= numeric.isin(spec.allowed_numeric)
            mask &= ~in_domain
        elif spec.kind == KIND_CATEGORICAL:
            mask = series.notna() & ~series.isin(spec.allowed_values or frozenset())
        if mask.any():
            nulled[spec.name] = int(mask.sum())
            out.loc[mask, spec.name] = np.nan
    return out, nulled


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def deduplicate(df: pd.DataFrame, id_col: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicates, then repeated identifiers (keep first).

    Rows are sorted by identifier first so that "keep first" is deterministic.
    """
    rows_before = len(df)
    exact_removed = int(df.duplicated().sum())
    out = df.drop_duplicates(keep="first")
    out = out.sort_values(id_col, kind="stable")
    id_removed = int(out.duplicated(subset=[id_col]).sum())
    out = out.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)
    return out, {
        "rows_before": rows_before,
        "exact_rows_removed": exact_removed,
        "duplicate_ids_removed": id_removed,
        "rows_after": len(out),
    }


# ---------------------------------------------------------------------------
# Guarded missing-value handling
# ---------------------------------------------------------------------------


def handle_missing(
    df: pd.DataFrame,
    cleaning: CleaningConfig,
    id_col: str,
    label_col: str,
    contract: SchemaContract = LOAN_CONTRACT,
) -> tuple[pd.DataFrame, list[dict[str, Any]], int]:
    """Drop rows without a valid target, then impute features with guards.

    Policy per feature column (fraction of missing values):
      * 0                      -> nothing to do
      * (0, low)               -> median / mode
      * [low, high]            -> median / mode + ``<col>__missing`` indicator
      * > high                 -> MissingDataError (never silently imputed)
    """
    out = df.copy()
    target_missing = int(out[label_col].isna().sum())
    out = out[out[label_col].notna()].reset_index(drop=True)
    out[label_col] = out[label_col].astype("int64")

    spec_map = contract.spec_map
    records: list[dict[str, Any]] = []
    for column in out.columns:
        if column in (id_col, label_col):
            continue
        missing = out[column].isna()
        fraction = float(missing.mean())
        if fraction == 0.0:
            continue
        if fraction > cleaning.missing_high_threshold:
            raise MissingDataError(
                f"column {column!r} has {fraction:.1%} missing values "
                f"(> {cleaning.missing_high_threshold:.0%}); refusing to impute"
            )
        spec = spec_map.get(column)
        is_numeric = spec.kind in (KIND_NUMERIC, KIND_LABEL) if spec else pd.api.types.is_numeric_dtype(out[column])
        if is_numeric:
            fill_value = out[column].median()
            strategy = "median"
        else:
            modes = out[column].mode(dropna=True)
            if modes.empty:
                raise MissingDataError(f"column {column!r} has no observed value to impute from")
            fill_value = modes.iloc[0]
            strategy = "mode"
        if pd.isna(fill_value):
            raise MissingDataError(f"cannot impute column {column!r}: no usable statistic")

        out[column] = out[column].fillna(fill_value)
        indicator_added = fraction >= cleaning.missing_low_threshold
        if indicator_added:
            out[f"{column}__missing"] = missing.astype("int8")
        records.append(
            {
                "column": column,
                "missing_count": int(missing.sum()),
                "missing_fraction": round(fraction, 6),
                "strategy": strategy,
                "fill_value": float(fill_value) if isinstance(fill_value, (int, float, np.number)) else str(fill_value),
                "indicator_added": indicator_added,
            }
        )
    return out, records, target_missing


# ---------------------------------------------------------------------------
# Outlier reporting (detection only - no rows are removed)
# ---------------------------------------------------------------------------


def detect_outliers(
    df: pd.DataFrame,
    numeric_cols: tuple[str, ...] | list[str],
    cleaning: CleaningConfig,
) -> dict[str, dict[str, float | int]]:
    """Count IQR and z-score outliers per numeric column."""
    report: dict[str, dict[str, float | int]] = {}
    for column in numeric_cols:
        if column not in df.columns:
            continue
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        soft_mask = (series < q1 - cleaning.iqr_k_soft * iqr) | (series > q3 + cleaning.iqr_k_soft * iqr)
        extreme_mask = (series < q1 - cleaning.iqr_k_extreme * iqr) | (
            series > q3 + cleaning.iqr_k_extreme * iqr
        )
        std = float(series.std(ddof=0))
        if std > 0:
            z_mask = ((series - series.mean()).abs() > cleaning.zscore_threshold * std)
            z_count = int(z_mask.sum())
        else:
            z_count = 0
        report[column] = {
            "n": int(series.size),
            "iqr_soft": int(soft_mask.sum()),
            "iqr_extreme": int(extreme_mask.sum()),
            "zscore": z_count,
            "lower_fence": float(q1 - cleaning.iqr_k_soft * iqr),
            "upper_fence": float(q3 + cleaning.iqr_k_soft * iqr),
        }
    return report


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def load_raw(cfg: AppConfig) -> pd.DataFrame:
    if not cfg.paths.raw_csv.exists():
        raise FileNotFoundError(
            f"raw dataset not found at {cfg.paths.raw_csv}; download it with "
            "`kaggle datasets download -d nikhil1e9/loan-default -p data/raw --unzip`"
        )
    return pd.read_csv(cfg.paths.raw_csv, low_memory=False)


def load_processed(cfg: AppConfig) -> pd.DataFrame:
    path = cfg.paths.processed_dir / "loan_clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m src.run_pipeline clean` first")
    return pd.read_parquet(path)


def content_sha256(df: pd.DataFrame) -> str:
    """Deterministic content hash of a frame (row order is part of the contract)."""
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_sha256(cfg: AppConfig) -> str:
    payload = asdict(cfg)
    payload.pop("config_path", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("pandas", "numpy", "pyarrow", "duckdb", "pyspark"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def run_cleaning(
    df: pd.DataFrame,
    cfg: AppConfig,
    contract: SchemaContract = LOAN_CONTRACT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pure, in-memory cleaning - callable with any frame that has the schema."""
    rows_in = len(df)
    raw_contract = validate_contract(df, contract)

    normalized = normalize(df, contract)
    sanitized, nulled = sanitize(normalized, contract)
    deduplicated, dedup_stats = deduplicate(sanitized, cfg.data.id_col)
    imputed, imputation, target_rows_dropped = handle_missing(
        deduplicated, cfg.cleaning, cfg.data.id_col, cfg.data.label_col, contract
    )
    outliers = detect_outliers(imputed, cfg.data.numeric_cols, cfg.cleaning)

    final = imputed.sort_values(cfg.data.id_col, kind="stable").reset_index(drop=True)
    clean_contract = validate_contract(final, contract)
    if not clean_contract.passed:
        raise CleaningError(
            "cleaned dataset still violates the contract: "
            f"{[v.to_dict() for v in clean_contract.errors]}"
        )

    report: dict[str, Any] = {
        "rows_in": rows_in,
        "rows_out": len(final),
        "raw_contract": raw_contract.summary(),
        "clean_contract": clean_contract.summary(),
        "nulled_domain_violations": nulled,
        "deduplication": dedup_stats,
        "target_rows_dropped": target_rows_dropped,
        "imputation": imputation,
        "outliers": outliers,
    }
    return final, report


def clean(cfg: AppConfig) -> dict[str, Any]:
    """Run the full cleaning stage and write Parquet + manifest."""
    raw = load_raw(cfg)
    cleaned, report = run_cleaning(raw, cfg)

    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cfg.paths.processed_dir / "loan_clean.parquet"
    cleaned.to_parquet(parquet_path, index=False)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(cfg.paths.raw_csv),
            "sha256": _file_sha256(cfg.paths.raw_csv),
            "bytes": cfg.paths.raw_csv.stat().st_size,
        },
        "output": {
            "path": str(parquet_path),
            "rows": len(cleaned),
            "columns": list(cleaned.columns),
            "content_sha256": content_sha256(cleaned),
        },
        "config_sha256": _config_sha256(cfg),
        "report": report,
        "versions": _versions(),
    }
    manifest_path = cfg.paths.processed_dir / "loan_clean_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    return {
        "parquet": str(parquet_path),
        "manifest": str(manifest_path),
        "rows": len(cleaned),
        "content_sha256": manifest["output"]["content_sha256"],
    }
