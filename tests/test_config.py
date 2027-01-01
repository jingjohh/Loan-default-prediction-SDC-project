"""Tests for the typed configuration layer."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import load_config, load_spark_config


def test_load_config_values(cfg):
    assert cfg.seed == 42
    assert cfg.data.id_col == "LoanID"
    assert cfg.data.label_col == "Default"
    assert cfg.data.id_col not in cfg.data.feature_cols
    assert len(cfg.data.numeric_cols) == 9
    assert len(cfg.data.categorical_cols) == 7
    assert abs(cfg.split.train + cfg.split.validation + cfg.split.test - 1.0) < 1e-9
    assert cfg.input.feature_source in ("team_pipeline", "raw", "artifact")
    assert cfg.modeling.cv_folds >= 3
    assert cfg.paths.raw_csv.is_absolute()


def test_paths_resolve_against_repo_root(cfg):
    root = Path(__file__).resolve().parents[1]
    assert cfg.paths.raw_csv == root / "data" / "raw" / "Loan_default.csv"


def test_invalid_split_sum_rejected(tmp_path):
    config = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    config["split"] = {"train": 0.5, "validation": 0.2, "test": 0.2}
    path = tmp_path / "configs" / "base.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_config(path)


def test_invalid_input_mode_rejected(tmp_path):
    config = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    config["input"]["feature_source"] = "magic"
    path = tmp_path / "configs" / "base.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="input.feature_source"):
        load_config(path)


def test_load_spark_config():
    settings = load_spark_config("configs/spark_local.yaml")
    assert settings.master.startswith("local[")
    assert settings.shuffle_partitions >= 1
