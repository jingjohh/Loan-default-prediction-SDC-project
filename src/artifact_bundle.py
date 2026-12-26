"""Versioned artifact bundle, fingerprints and policy/manifest IO.

Central place for deterministic hashes used to gate `--reuse-cv` and to
describe the saved model bundle (`models/artifact_manifest.json`,
`models/policy.json`, `models/model_vocabulary.json` schema v2).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from .decision_policy import validate_platt, validate_policy

SCHEMA_VERSION = "2.0"
MANIFEST_FILE = "artifact_manifest.json"
POLICY_FILE = "policy.json"
VOCABULARY_FILE = "model_vocabulary.json"

MANIFEST_REQUIRED_KEYS = (
    "schema_version",
    "artifact_id",
    "model_version",
    "created_at",
    "git_commit",
    "config_sha256",
    "clean_content_sha256",
    "split_summary_sha256",
    "feature_source",
    "feature_stage_fingerprint",
    "low_income_threshold",
    "numeric_cols",
    "categorical_cols",
    "vector_col",
    "classifier",
    "vocabularies",
    "normalization",
    "unknown_category_policy",
    "imputer_medians",
    "scaler_mean",
    "scaler_std",
    "policy_name",
    "policy_version",
    "threshold_raw",
    "threshold_calibrated",
    "platt",
    "policy_sha256",
    "runtime_versions",
    "supported_modes",
    "unsupported_modes",
    "parity",
    "artifact_fingerprint",
)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_text(canonical_json(payload))


def file_sha256(path: str | Path) -> str:
    """Hash a file's bytes, or a Parquet directory's data files deterministically.

    Spark writes Parquet outputs as a directory whose part-file names embed
    random UUIDs, so directory hashing combines the sorted per-file digests of
    data files (skipping Spark metadata such as _SUCCESS and hidden files).
    """
    target = Path(path)
    if target.is_dir():
        digests: list[str] = []
        for child in sorted(target.rglob("*")):
            if not child.is_file():
                continue
            if any(part.startswith((".", "_")) for part in child.relative_to(target).parts):
                continue
            digests.append(file_sha256(child))
        if not digests:
            raise FileNotFoundError(f"no data files found under artifact directory {target}")
        return sha256_text("\n".join(sorted(digests)))
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return target


def git_commit(start: str | Path | None = None) -> str:
    """Return the current git commit SHA, or "unknown" outside a git checkout."""
    root = Path(start) if start is not None else Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else "unknown"


def runtime_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("pandas", "numpy", "pyarrow", "pyspark", "torch", "scikit-learn"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def config_fingerprint_payload(cfg) -> dict[str, Any]:
    """Canonical, path-independent view of the configuration affecting modeling."""
    return {
        "seed": cfg.seed,
        "data": asdict(cfg.data),
        "input": {
            "feature_source": cfg.input.feature_source,
            "vector_col": cfg.input.vector_col,
        },
        "cleaning": asdict(cfg.cleaning),
        "split": asdict(cfg.split),
        "features": asdict(cfg.features),
        "modeling": asdict(cfg.modeling),
    }


def config_sha256(cfg) -> str:
    return sha256_json(config_fingerprint_payload(cfg))


def clean_content_sha256(cfg) -> str | None:
    manifest_path = cfg.paths.processed_dir / "loan_clean_manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = read_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return None
    value = manifest.get("output", {}).get("content_sha256")
    return str(value) if value else None


def split_summary_sha256(cfg) -> str | None:
    summary_path = cfg.paths.processed_dir / "splits" / "split_summary.json"
    if not summary_path.exists():
        return None
    return file_sha256(summary_path)


def model_zoo_signature(seed: int) -> dict[str, Any]:
    from .models import model_zoo

    signature: dict[str, Any] = {}
    for key, spec in model_zoo(seed).items():
        signature[key] = {
            "base_grid": spec.base_grid,
            "extended_grid": spec.extended_grid,
            "needs_scaling": spec.needs_scaling,
        }
    return signature


def cv_fingerprint(cfg, code_version: str | None = None) -> dict[str, Any]:
    """Fingerprint of everything that can change cross-validation results."""
    versions = runtime_versions()
    components = {
        "seed": cfg.seed,
        "config_sha256": config_sha256(cfg),
        "clean_content_sha256": clean_content_sha256(cfg),
        "split_summary_sha256": split_summary_sha256(cfg),
        "feature_source": cfg.input.feature_source,
        "low_income_quantile": cfg.features.low_income_quantile,
        "model_zoo": model_zoo_signature(cfg.seed),
        "code_version": code_version or git_commit(),
        "runtime_versions": {
            key: versions[key] for key in ("python", "pyspark", "torch", "numpy") if key in versions
        },
    }
    return {"fingerprint": sha256_json(components), "components": components}


def verify_cv_fingerprint(champion: dict[str, Any], cfg, log=None) -> str:
    """Recompute the current CV fingerprint and require an exact champion match."""
    stored = champion.get("cv_fingerprint")
    if not isinstance(stored, str) or not stored:
        raise ValueError(
            "champion.json has no cv_fingerprint (stale pre-hotfix cache); "
            "re-run model without --reuse-cv"
        )
    current = cv_fingerprint(cfg)
    if stored != current["fingerprint"]:
        changed = [
            key
            for key, value in current["components"].items()
            if (champion.get("cv_fingerprint_components") or {}).get(key) != value
        ]
        detail = f" changed components: {changed}" if changed else ""
        raise ValueError(
            "champion.json fingerprint does not match the current config/data/split/model zoo/code; "
            f"refusing --reuse-cv (stored={stored[:12]}, current={current['fingerprint'][:12]}).{detail} "
            "Re-run model without --reuse-cv."
        )
    if log is not None:
        log(f"[cv] reuse fingerprint verified: {stored[:12]}")
    return stored


def policy_body_sha256(policy: dict[str, Any]) -> str:
    body = {key: value for key, value in policy.items() if key != "artifact_fingerprint"}
    return sha256_json(body)


def manifest_fingerprint(manifest: dict[str, Any]) -> str:
    # Export-specific representation details (written later by export_model) are
    # excluded so the core artifact/policy fingerprint stays stable across export.
    volatile = {
        "artifact_fingerprint",
        "created_at",
        "parity",
        "export",
        "vocabularies",
        "supported_modes",
        "unsupported_modes",
        "imputer_medians",
        "scaler_mean",
        "scaler_std",
        "normalization",
        "unknown_category_policy",
    }
    body = {key: value for key, value in manifest.items() if key not in volatile}
    return sha256_json(body)


def validate_manifest(payload: dict[str, Any], require_export: bool = False) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("artifact manifest must be a JSON object")
    missing = [key for key in MANIFEST_REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"artifact manifest is missing required keys: {missing}")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported manifest schema_version {payload['schema_version']!r}; expected {SCHEMA_VERSION!r}"
        )
    stored_fingerprint = payload["artifact_fingerprint"]
    expected_fingerprint = manifest_fingerprint(payload)
    if stored_fingerprint != expected_fingerprint:
        raise ValueError(
            "artifact_fingerprint does not match the manifest content: "
            f"{stored_fingerprint!r} vs {expected_fingerprint!r}"
        )
    numeric = payload["numeric_cols"]
    categorical = payload["categorical_cols"]
    if not isinstance(numeric, list) or not isinstance(categorical, list):
        raise ValueError("numeric_cols and categorical_cols must be lists")
    if set(numeric) & set(categorical):
        raise ValueError("numeric_cols and categorical_cols overlap")
    threshold_raw = float(payload["threshold_raw"])
    threshold_calibrated = float(payload["threshold_calibrated"])
    if not math.isfinite(threshold_raw) or not math.isfinite(threshold_calibrated):
        raise ValueError("manifest thresholds must be finite")
    validate_platt(payload["platt"])
    if not isinstance(payload["supported_modes"], list):
        raise ValueError("supported_modes must be a list")
    if require_export:
        if "torch_cpu" not in payload["supported_modes"]:
            raise ValueError("manifest does not declare torch_cpu as a supported mode")
        if not isinstance(payload.get("export"), dict) or not payload["export"]:
            raise ValueError("manifest has no export section; run the export stage first")
        vocabularies = payload.get("vocabularies")
        if not isinstance(vocabularies, dict) or set(vocabularies) != set(categorical):
            raise ValueError("manifest vocabularies must cover every categorical column")
        if not isinstance(payload.get("normalization"), dict) or not payload["normalization"]:
            raise ValueError("manifest normalization rules are missing")
        if not payload.get("unknown_category_policy"):
            raise ValueError("manifest unknown_category_policy is missing")
    return payload


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    payload = dict(manifest)
    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    payload.pop("artifact_fingerprint", None)
    payload["artifact_fingerprint"] = manifest_fingerprint(payload)
    validate_manifest(payload)
    return write_json(path, payload)


def load_manifest(path: str | Path, require_export: bool = False) -> dict[str, Any]:
    payload = read_json(path)
    return validate_manifest(payload, require_export=require_export)


def update_manifest(path: str | Path, updates: dict[str, Any]) -> dict[str, Any]:
    payload = load_manifest(path)
    payload.update(updates)
    payload.pop("artifact_fingerprint", None)
    payload["artifact_fingerprint"] = manifest_fingerprint(payload)
    validate_manifest(payload)
    write_json(path, payload)
    return payload


def write_policy(path: str | Path, policy: dict[str, Any]) -> Path:
    validate_policy(policy)
    return write_json(path, policy)


def load_policy(path: str | Path) -> dict[str, Any]:
    return validate_policy(read_json(path))

