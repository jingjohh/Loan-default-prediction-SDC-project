"""Cleaning pipeline for the loan dataset.

Stages (each one logged, never silent):

    load -> validate(raw) -> normalize -> sanitize -> deduplicate
         -> drop invalid target -> fail-fast missingness check -> outlier report
         -> validate(clean) -> Parquet + manifest

Feature missingness is fail-fast (no global learned imputation before the
train/validation/test split). Numeric imputation for pipeline-generated nulls
and inference nulls is fitted per fold inside the Spark pipeline (Imputer
stage). The ``missing_low_threshold``/``missing_high_threshold`` settings
remain in the config for compatibility and reporting only.

``winsorize_lower_q``/``winsorize_upper_q`` are intentionally unused:
outliers are detected and reported (IQR/z-score counts) but never clipped or
removed, so the cleaned dataset matches the raw input contract.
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


def normalization_rules(contract: SchemaContract = LOAN_CONTRACT) -> dict[str, Any]:
    """Serializable text canonicalization rules shared with the raw-input adapters."""
    return {
        "text": {
            "apostrophe_map": dict(_APOSTROPHE_MAP),
            "whitespace": "trim and collapse repeated whitespace",
        },
        "canonical_vocabularies": {
            spec.name: canonical_vocabulary(spec.allowed_values)
            for spec in contract.columns
            if spec.kind == KIND_CATEGORICAL
        },
    }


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
    """Drop rows without a valid target, then fail fast on feature missingness.

    Full-data imputation before the split would leak statistics across folds,
    so cleaning never learns medians/modes. Pipeline-generated nulls (guarded
    divisions, streaming nulls) are handled by the fold-local Spark Imputer.
    """
    out = df.copy()
    target_missing = int(out[label_col].isna().sum())
    out = out[out[label_col].notna()].reset_index(drop=True)
    out[label_col] = out[label_col].astype("int64")

    missing_by_column: dict[str, int] = {}
    for column in out.columns:
        if column in (id_col, label_col):
            continue
        missing_count = int(out[column].isna().sum())
        if missing_count:
            missing_by_column[column] = missing_count
    if missing_by_column:
        total_missing = sum(missing_by_column.values())
        fraction = total_missing / max(len(out), 1)
        raise MissingDataError(
            f"feature columns contain {total_missing} missing value(s) ({fraction:.1%}) in "
            f"{sorted(missing_by_column)}; cleaning is fail-fast and never imputes globally "
            "(pipeline imputation is fitted per fold)"
        )
    return out, [], target_missing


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
    if rows_in == 0:
        raise CleaningError("cannot clean an empty dataset: no rows to validate")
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
        "missing_value_policy": "fail_fast_no_global_imputation",
        "outliers": outliers,
        "outlier_policy": "detect_and_report_only_no_winsorization",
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
