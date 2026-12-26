"""WP-3 artifact-bundle contract tests: Spark raw transform, Torch export, adapters, loaders."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from src import decision_policy, evaluation, export_torch
from src.artifact_bundle import (
    MANIFEST_FILE,
    POLICY_FILE,
    SCHEMA_VERSION,
    VOCABULARY_FILE,
    clean_content_sha256,
    config_sha256,
    file_sha256,
    git_commit,
    load_manifest,
    load_policy,
    policy_body_sha256,
    read_json,
    runtime_versions,
    sha256_json,
    split_summary_sha256,
    update_manifest,
    write_manifest,
    write_policy,
    write_json,
)
from src.cleaning import normalization_rules
from src.config import ensure_output_dirs, load_config
from src.export_torch import (
    ExportError,
    LoanDefaultScorer,
    RawInputError,
    RawTorchScorer,
    _make_scorer,
    encode_raw_records,
    export_model,
    validate_vocabulary,
)
from src.feature_adapter import (
    FeatureError,
    build_team_stages,
    load_feature_inputs,
    resolved_feature_metadata,
)
from src.features import ENGINEERED_COLS
from src.models import build_pipeline, model_zoo, set_classifier_params
from src.splitting import split_and_save
from src.training import _collect_predictions, add_class_weight, save_selected_model


def _make_frame(n: int = 400, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "LoanID": [f"L{index:06d}" for index in range(n)],
            "Age": rng.integers(18, 70, n),
            "Income": rng.integers(15_000, 150_000, n),
            "LoanAmount": rng.integers(5_000, 250_000, n),
            "CreditScore": rng.integers(300, 850, n),
            "MonthsEmployed": rng.integers(0, 120, n),
            "NumCreditLines": rng.integers(1, 5, n),
            "InterestRate": np.round(rng.uniform(2, 25, n), 2),
            "LoanTerm": rng.choice([12, 24, 36, 48, 60], n),
            "DTIRatio": np.round(rng.uniform(0.1, 0.9, n), 2),
            "Education": rng.choice(["PhD", "Master's", "Bachelor's", "High School"], n),
            "EmploymentType": rng.choice(["Full-time", "Part-time", "Self-employed", "Unemployed"], n),
            "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n),
            "HasMortgage": rng.choice(["Yes", "No"], n),
            "HasDependents": rng.choice(["Yes", "No"], n),
            "LoanPurpose": rng.choice(["Home", "Auto", "Education", "Business", "Other"], n),
            "HasCoSigner": rng.choice(["Yes", "No"], n),
        }
    )
    logit = (
        -1.2
        + 0.25 * (df["InterestRate"].to_numpy() - 12.0)
        - 0.00003 * (df["Income"].to_numpy() - 80_000.0)
        - 0.012 * (df["CreditScore"].to_numpy() - 550.0)
    )
    df["Default"] = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return df, df


def _tmp_cfg(tmp_path: Path, base, *, source: str = "team_pipeline", artifact_path: Path | None = None):
    cfg = replace(
        base,
        paths=replace(
            base.paths,
            processed_dir=tmp_path / "processed",
            outputs_dir=tmp_path / "outputs",
            figures_dir=tmp_path / "figures",
            tables_dir=tmp_path / "tables",
            metrics_dir=tmp_path / "metrics",
            models_dir=tmp_path / "models",
        ),
        input=replace(
            base.input,
            feature_source=source,
            artifact_path=artifact_path if artifact_path is not None else base.input.artifact_path,
        ),
    )
    ensure_output_dirs(cfg)
    return cfg


def _prepare_bundle(spark, tmp_path: Path, cfg, *, classifier: str = "lr", rows: int = 320):
    df, _ = _make_frame(rows)
    split_at = int(rows * 0.8)
    train_sdf = spark.createDataFrame(df.iloc[:split_at]).cache()
    valid_sdf = spark.createDataFrame(df.iloc[split_at:]).cache()
    validation_dir = cfg.paths.processed_dir / "splits" / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    valid_sdf.write.mode("overwrite").parquet(str(validation_dir))
    clean_manifest = cfg.paths.processed_dir / "loan_clean_manifest.json"
    clean_manifest.write_text(json.dumps({"output": {"content_sha256": "abc123"}}), encoding="utf-8")

    inputs = load_feature_inputs(spark, cfg, df=train_sdf)
    team_meta: dict[str, object] = {}
    stages = None
    if inputs.source == "team_pipeline":
        stages, team_meta = build_team_stages(cfg, train_sdf)
    weighted, _ = add_class_weight(train_sdf, cfg.data.label_col, 1.0)
    spec = model_zoo(cfg.seed)[classifier]
    pipeline = build_pipeline(
        spec,
        inputs.numeric_cols,
        inputs.categorical_cols,
        cfg.data.label_col,
        weight_col="class_weight",
        external_stages=stages,
    )
    params = {"regParam": 0.01, "elasticNetParam": 0.0} if classifier == "lr" else {"maxDepth": 3}
    set_classifier_params(pipeline, params)
    model = pipeline.fit(weighted)
    train_rows = train_sdf.count()

    vpdf = _collect_predictions(model.transform(valid_sdf), cfg)
    y_true = vpdf[cfg.data.label_col].to_numpy()
    y_prob = vpdf["probability_raw"].to_numpy()
    threshold_info = evaluation.choose_thresholds(
        y_true,
        y_prob,
        recall_floor=cfg.modeling.recall_floor,
        cost_fn=cfg.modeling.cost_fn,
        cost_fp=cfg.modeling.cost_fp,
    )
    platt = decision_policy.validate_platt(evaluation.fit_platt(y_true, y_prob))
    assert platt is not None and platt["a"] > 0
    model_version = f"{classifier}@test"
    policy = decision_policy.build_policy(
        threshold_info, platt, model_version=model_version, artifact_fingerprint=None
    )
    feature_stage_fingerprint = sha256_json(
        {
            "features": resolved_feature_metadata(inputs),
            "team_features": team_meta,
            "outer_low_income_threshold": team_meta.get("low_income_threshold"),
        }
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": model_version,
        "model_version": model_version,
        "created_at": "2026-01-01T00:00:00+00:00",
        "git_commit": git_commit(),
        "config_sha256": config_sha256(cfg),
        "clean_content_sha256": clean_content_sha256(cfg),
        "split_summary_sha256": split_summary_sha256(cfg),
        "feature_source": inputs.source,
        "feature_stage_fingerprint": feature_stage_fingerprint,
        "low_income_threshold": team_meta.get("low_income_threshold"),
        "numeric_cols": list(inputs.numeric_cols),
        "categorical_cols": list(inputs.categorical_cols),
        "vector_col": inputs.vector_col,
        "classifier": {
            "class": type(model.stages[-1]).__name__,
            "model_key": classifier,
            "params": params,
            "weight_multiplier": 1.0,
        },
        "vocabularies": {},
        "normalization": normalization_rules(),
        "unknown_category_policy": "len(vocabulary) for every categorical column (Spark handleInvalid=keep)",
        "imputer_medians": None,
        "scaler_mean": None,
        "scaler_std": None,
        "policy_name": policy["policy_name"],
        "policy_version": policy["policy_version"],
        "threshold_raw": policy["threshold_raw"],
        "threshold_calibrated": policy["threshold_calibrated"],
        "platt": platt,
        "policy_sha256": policy_body_sha256(policy),
        "runtime_versions": runtime_versions(),
        "supported_modes": ["spark_pipeline"],
        "unsupported_modes": ["torch_tree_export", "artifact_vector_export"],
        "parity": None,
    }
    manifest_path = write_manifest(cfg.paths.models_dir / MANIFEST_FILE, manifest)
    saved_manifest = read_json(manifest_path)
    policy = decision_policy.build_policy(
        threshold_info,
        platt,
        model_version=model_version,
        artifact_fingerprint=saved_manifest["artifact_fingerprint"],
    )
    assert policy_body_sha256(policy) == saved_manifest["policy_sha256"]
    write_policy(cfg.paths.models_dir / POLICY_FILE, policy)
    save_selected_model(
        cfg,
        model,
        {"model": classifier, "display_name": classifier.upper(), "params": params},
        1.0,
        train_rows,
        extra_metadata={
            "model_version": model_version,
            "artifact_fingerprint": saved_manifest["artifact_fingerprint"],
        },
    )
    return {
        "cfg": cfg,
        "df": df,
        "train": train_sdf,
        "valid": valid_sdf,
        "model": model,
        "manifest": saved_manifest,
        "policy": policy,
        "threshold_info": threshold_info,
        "platt": platt,
        "team_meta": team_meta,
        "inputs": inputs,
        "raw_valid": df.iloc[split_at:].copy(),
    }


@pytest.fixture(scope="module")
def team_bundle(spark, tmp_path_factory):
    base = load_config()
    tmp = tmp_path_factory.mktemp("artifact_bundle")
    cfg = _tmp_cfg(tmp, base, source="team_pipeline")
    bundle = _prepare_bundle(spark, tmp, cfg, classifier="lr")
    bundle["export"] = export_model(cfg, spark)
    bundle["tmp"] = tmp
    yield bundle
    bundle["train"].unpersist()
    bundle["valid"].unpersist()


def test_export_bundle_end_to_end_parity_and_cpu_reload(team_bundle):
    cfg = team_bundle["cfg"]
    models_dir = cfg.paths.models_dir
    result = team_bundle["export"]
    assert result["classifier"] == "LogisticRegressionModel"
    assert result["fixture_split"] == "validation"
    assert result["supported_modes"] == ["spark_pipeline", "torch_cpu"]
    assert "torch_tree_export" in result["unsupported_modes"]
    assert "artifact_vector_export" in result["unsupported_modes"]
    assert result["calibrated"] is True
    for name in ("model.pt", "model_calibrated.pt", VOCABULARY_FILE, MANIFEST_FILE, POLICY_FILE):
        assert (models_dir / name).exists(), name
    assert (cfg.paths.metrics_dir / "export_parity.json").exists()

    manifest = load_manifest(models_dir / MANIFEST_FILE, require_export=True)
    policy = load_policy(models_dir / POLICY_FILE)
    assert manifest["artifact_fingerprint"] == policy["artifact_fingerprint"]
    assert manifest["policy_sha256"] == policy_body_sha256(policy)
    assert manifest["export"]["fixture_split"] == "validation"
    assert manifest["export"]["classifier"] == "LogisticRegressionModel"
    assert manifest["parity"]["fixture"]["split"] == "validation"
    assert manifest["parity"]["decisions"]["threshold_raw"] == pytest.approx(policy["threshold_raw"])
    # Export-time manifest updates must not change the policy fingerprint.
    assert manifest["artifact_fingerprint"] == team_bundle["manifest"]["artifact_fingerprint"]
    assert manifest["threshold_raw"] == pytest.approx(policy["threshold_raw"])
    assert manifest["threshold_calibrated"] == pytest.approx(policy["threshold_calibrated"])

    parity = manifest["parity"]
    assert parity["devices"]["cpu"]["max_abs_delta"] <= export_torch.PARITY_TOLERANCE
    assert parity["decisions"]["mismatches"] >= 0
    assert parity["raw_adapter"]["rows"] > 0
    assert parity["raw_adapter"]["max_abs_delta"] <= export_torch.PARITY_TOLERANCE
    assert parity["reload_cpu"]["devices"]["cpu"]["max_abs_delta"] <= export_torch.PARITY_TOLERANCE
    assert parity["platt"]["devices"]["cpu"]["max_abs_delta"] <= export_torch.PARITY_TOLERANCE
    assert parity["feature_parity"]["note"]

    # The exported module reloads on CPU and returns finite probabilities.
    loaded = export_torch._jit_load(models_dir / "model.pt")
    raw_columns = manifest["parity"]["fixture"]["columns"]
    fixture = team_bundle["raw_valid"][raw_columns].head(10)
    scorer = RawTorchScorer.from_bundle(models_dir)
    numeric, categorical = scorer._tensors(fixture.to_dict(orient="records"))
    with torch.no_grad():
        output = loaded(numeric, categorical)
    assert output.device.type == "cpu"
    values = output.numpy().astype(np.float64)
    assert values.shape == (10,)
    assert np.isfinite(values).all()


def test_spark_pipeline_transforms_raw_rows_without_label_or_weight(team_bundle, spark):
    cfg = team_bundle["cfg"]
    models_dir = cfg.paths.models_dir
    manifest = load_manifest(models_dir / MANIFEST_FILE, require_export=True)
    raw_columns = manifest["parity"]["fixture"]["columns"]
    raw_frame = team_bundle["raw_valid"][raw_columns].head(15)
    assert cfg.data.label_col not in raw_frame.columns
    assert "class_weight" not in raw_frame.columns
    sdf = spark.createDataFrame(raw_frame)
    reloaded = PipelineModel.load(str(models_dir / "loan_default_pipeline"))
    scored = reloaded.transform(sdf)
    pdf = scored.select("probability").toPandas()
    probability = np.vstack(pdf["probability"].to_numpy())[:, 1].astype(np.float64)
    assert probability.shape == (15,)
    assert np.isfinite(probability).all()
    # Probability parity against the exported raw scorer for the same rows.
    scorer = RawTorchScorer.from_bundle(models_dir)
    torch_probability = scorer.predict_raw(raw_frame.to_dict(orient="records"))
    assert np.max(np.abs(probability - torch_probability)) <= export_torch.PARITY_TOLERANCE


def test_raw_torch_scorer_bundle_outputs_and_decisions(team_bundle):
    cfg = team_bundle["cfg"]
    models_dir = cfg.paths.models_dir
    scorer = RawTorchScorer.from_bundle(models_dir)
    rows = team_bundle["raw_valid"].drop(columns=[cfg.data.label_col]).head(12).to_dict(orient="records")
    # Dirt that the canonicalization layer must normalize before encoding.
    rows[0]["Education"] = "  phd "
    rows[1]["HasMortgage"] = "yes"
    rows[2]["Education"] = "__UNSEEN_CATEGORY__"
    rows[3]["Income"] = None
    rows[4]["DTIRatio"] = None
    raw_rows = team_bundle["raw_valid"].drop(columns=[cfg.data.label_col]).head(12).to_dict(orient="records")
    clean_raw = scorer.predict_raw(raw_rows)
    clean_calibrated = scorer.predict_calibrated(raw_rows)
    decisions = scorer.decide(clean_raw)
    assert decisions.tolist() == decision_policy.apply_policy(
        clean_raw, float(scorer.policy["threshold_raw"])
    ).tolist()
    edge_results = scorer.predict(rows)
    assert len(edge_results) == 12
    for entry in edge_results:
        assert np.isfinite(entry["probability_raw"])
        assert np.isfinite(entry["probability_calibrated"])
        assert entry["prediction_official"] in (0, 1)
    # Calibrated probability matches the Platt transform of the raw probability.
    platt = scorer.policy["calibration"]["platt"]
    clipped = np.clip(clean_raw, 1e-7, 1 - 1e-7)
    expected = 1.0 / (1.0 + np.exp(-(platt["a"] * np.log(clipped / (1 - clipped)) + platt["b"])))
    assert np.max(np.abs(clean_calibrated - expected)) <= export_torch.PARITY_TOLERANCE
    # Deterministic decisions across repeated calls.
    assert scorer.predict(rows) == scorer.predict(rows)


def test_manifest_policy_vocabulary_loaders_reject_tampering(team_bundle, tmp_path):
    models_dir = team_bundle["cfg"].paths.models_dir
    manifest_path = models_dir / MANIFEST_FILE
    manifest = load_manifest(manifest_path, require_export=True)
    policy = load_policy(models_dir / POLICY_FILE)
    vocabulary = read_json(models_dir / VOCABULARY_FILE)
    assert validate_vocabulary(vocabulary) is vocabulary

    # Tampered manifest field without recomputing artifact_fingerprint is rejected.
    tampered = dict(manifest)
    tampered["threshold_raw"] = float(manifest["threshold_raw"]) + 0.01
    bad_path = tmp_path / "tampered_manifest.json"
    write_json(bad_path, tampered)
    with pytest.raises(ValueError, match="artifact_fingerprint does not match"):
        load_manifest(bad_path)

    # Missing required key is rejected.
    missing = dict(manifest)
    missing.pop("platt")
    missing_path = tmp_path / "missing_manifest.json"
    write_json(missing_path, missing)
    with pytest.raises(ValueError, match="missing required keys"):
        load_manifest(missing_path)

    # A manifest without export data fails require_export=True.
    pre_export = json.loads(json.dumps(manifest))
    pre_export["supported_modes"] = ["spark_pipeline"]
    pre_export.pop("export", None)
    pre_export.pop("artifact_fingerprint", None)
    pre_export_path = write_manifest(tmp_path / "pre_export.json", pre_export)
    load_manifest(pre_export_path)  # readable without export requirement
    with pytest.raises(ValueError, match="torch_cpu"):
        load_manifest(pre_export_path, require_export=True)

    # Policy validation catches inconsistent threshold/calibration/version.
    bad_policy = dict(policy)
    bad_policy["threshold_raw"] = float(policy["threshold_raw"]) + 0.1
    with pytest.raises(ValueError, match="threshold_calibrated"):
        decision_policy.validate_policy(bad_policy)
    bad_version = dict(policy, policy_version="9.9")
    with pytest.raises(ValueError, match="policy_version"):
        decision_policy.validate_policy(bad_version)
    bad_cal_policy = dict(policy)
    bad_cal_policy["calibration"] = {"platt": {"a": -1.0, "b": 0.0}, "clipped_bounds": [1e-7, 1 - 1e-7]}
    with pytest.raises(ValueError, match="must be > 0"):
        decision_policy.validate_policy(bad_cal_policy)

    # Vocabulary schema v2 validation catches bad schema/unknown codes/coverage.
    bad_schema = dict(vocabulary, schema_version="1.0")
    with pytest.raises(ValueError, match="schema_version"):
        validate_vocabulary(bad_schema)
    bad_unknown = json.loads(json.dumps(vocabulary))
    first_column = voucher_column = next(iter(bad_unknown["categorical_cols"]))
    bad_unknown["unknown_codes"][first_column] = len(bad_unknown["vocabularies"][voucher_column]) + 5
    with pytest.raises(ValueError, match="unknown_codes"):
        validate_vocabulary(bad_unknown)
    missing_vocab = json.loads(json.dumps(vocabulary))
    missing_vocab["vocabularies"].pop(first_column)
    with pytest.raises(ValueError, match="cover every categorical column"):
        validate_vocabulary(missing_vocab)
    bad_threshold = dict(vocabulary, threshold_calibrated=float(vocabulary["threshold_calibrated"]) + 0.2)
    with pytest.raises(ValueError, match="threshold_calibrated does not match"):
        validate_vocabulary(bad_threshold)


def test_raw_torch_scorer_rejects_policy_threshold_mismatch(team_bundle, tmp_path):
    src_dir = team_bundle["cfg"].paths.models_dir
    clone = tmp_path / "models"
    clone.mkdir()
    for name in ("model.pt", "model_calibrated.pt", VOCABULARY_FILE, MANIFEST_FILE):
        shutil.copy2(src_dir / name, clone / name)
    policy = load_policy(src_dir / POLICY_FILE)
    new_raw = float(policy["threshold_raw"]) + 0.05
    policy["threshold_raw"] = new_raw
    if policy.get("calibration") and policy["calibration"].get("platt"):
        policy["threshold_calibrated"] = decision_policy.platt_threshold(
            new_raw, policy["calibration"]["platt"]
        )
    else:
        policy["threshold_calibrated"] = new_raw
    write_policy(clone / POLICY_FILE, policy)
    with pytest.raises(ValueError, match="threshold_raw disagrees"):
        RawTorchScorer.from_bundle(clone)

    # Tampered vocabulary fingerprint vs manifest is rejected too.
    manifest = read_json(clone / MANIFEST_FILE)
    vocabulary = read_json(clone / VOCABULARY_FILE)
    vocabulary["model_version"] = "other@version"
    write_json(clone / VOCABULARY_FILE, vocabulary)
    with pytest.raises(ValueError, match="model_version disagrees"):
        RawTorchScorer.from_bundle(clone)
    assert manifest["artifact_fingerprint"]


def test_export_rejects_preassembled_vector_artifact(team_bundle, tmp_path, spark):
    src_dir = team_bundle["cfg"].paths.models_dir
    clone_root = tmp_path / "bundle"
    models_dir = clone_root / "models"
    models_dir.mkdir(parents=True)
    for name in (MANIFEST_FILE, POLICY_FILE):
        shutil.copy2(src_dir / name, models_dir / name)
    shutil.copytree(src_dir / "loan_default_pipeline", models_dir / "loan_default_pipeline")
    manifest = update_manifest(models_dir / MANIFEST_FILE, {"vector_col": "_preassembled"})
    policy = read_json(models_dir / POLICY_FILE)
    policy["artifact_fingerprint"] = manifest["artifact_fingerprint"]
    write_policy(models_dir / POLICY_FILE, policy)
    cfg = replace(
        team_bundle["cfg"],
        paths=replace(
            team_bundle["cfg"].paths,
            models_dir=models_dir,
            metrics_dir=clone_root / "metrics",
        ),
    )
    ensure_output_dirs(cfg)
    with pytest.raises(ExportError, match="vector artifact mode"):
        export_model(cfg, spark)


def test_export_rejects_tree_classifier(tmp_path, spark):
    base = load_config()
    cfg = _tmp_cfg(tmp_path, base, source="raw")
    _prepare_bundle(spark, tmp_path, cfg, classifier="dt", rows=200)
    with pytest.raises(ExportError, match="logistic regression only"):
        export_model(cfg, spark)
    assert not (cfg.paths.models_dir / "model.pt").exists()


def test_export_supports_raw_non_team_pipeline_without_imputer(tmp_path, spark):
    base = load_config()
    cfg = _tmp_cfg(tmp_path, base, source="raw")
    bundle = _prepare_bundle(spark, tmp_path, cfg, classifier="lr", rows=260)
    result = export_model(cfg, spark)
    models_dir = cfg.paths.models_dir
    manifest = load_manifest(models_dir / MANIFEST_FILE, require_export=True)
    assert result["max_abs_delta"] <= export_torch.PARITY_TOLERANCE
    assert manifest["feature_source"] == "raw"
    assert manifest["imputer_medians"] is None
    assert manifest["parity"]["feature_parity"]["rows"] > 0
    assert manifest["parity"]["feature_parity"]["max_abs_delta"] <= 1e-5
    assert manifest["parity"]["fixture"]["split"] == "validation"
    vocabulary = read_json(models_dir / VOCABULARY_FILE)
    assert vocabulary["numeric_cols"] == list(bundle["inputs"].numeric_cols)
    assert set(vocabulary["vocabularies"]) == set(bundle["inputs"].categorical_cols)
    # Missing numeric is rejected because a raw pipeline without an Imputer cannot score it.
    scorer = RawTorchScorer.from_bundle(models_dir)
    row = bundle["raw_valid"].drop(columns=[cfg.data.label_col]).iloc[0].to_dict()
    row["Age"] = None
    with pytest.raises(RawInputError, match="no imputation stage"):
        scorer.predict_raw([row])


def test_encode_raw_records_contract():
    normalization = normalization_rules()
    vocabularies = {"Education": ["Bachelor's", "High School", "Master's", "PhD"]}
    records = [
        {"Age": 30, "Income": 50000, "Education": "  phd "},
        {"Age": "41.5", "Income": 60000.0, "Education": "Master\u2019s"},
        {"Age": 50, "Income": 70000, "Education": "__UNSEEN__"},
        {"Age": 60, "Income": None, "Education": None},
    ]
    numeric, categorical = encode_raw_records(
        records,
        numeric_cols=["Age", "Income"],
        categorical_cols=["Education"],
        vocabularies=vocabularies,
        normalization=normalization,
        allow_missing_numeric=True,
    )
    assert numeric.shape == (4, 2)
    assert numeric[0, 0].item() == 30.0
    assert numeric[1, 0].item() == 41.5
    assert np.isnan(numeric[3, 1].item())
    assert categorical.tolist() == [[3], [2], [4], [4]]

    common = dict(
        numeric_cols=["Age", "Income"],
        categorical_cols=["Education"],
        vocabularies=vocabularies,
        normalization=normalization,
    )
    with pytest.raises(RawInputError, match="no imputation stage"):
        encode_raw_records(records, **common)
    with pytest.raises(RawInputError, match="no raw records"):
        encode_raw_records([], **common, allow_missing_numeric=True)
    with pytest.raises(RawInputError, match="missing required columns"):
        encode_raw_records([{"Age": 30}], **common, allow_missing_numeric=True)
    with pytest.raises(RawInputError, match="must be finite"):
        encode_raw_records(
            [{"Age": float("inf"), "Income": 1.0, "Education": "PhD"}], **common, allow_missing_numeric=True
        )
    # NaN is treated as a missing numeric (like None): allowed only with imputation.
    nan_numeric, _ = encode_raw_records(
        [{"Age": float("nan"), "Income": 1.0, "Education": "PhD"}], **common, allow_missing_numeric=True
    )
    assert torch.isnan(nan_numeric[0, 0]).item()
    with pytest.raises(RawInputError, match="no imputation stage"):
        encode_raw_records([{"Age": float("nan"), "Income": 1.0, "Education": "PhD"}], **common)
    with pytest.raises(RawInputError, match="could not be parsed"):
        encode_raw_records(
            [{"Age": "abc", "Income": 1.0, "Education": "PhD"}], **common, allow_missing_numeric=True
        )
    with pytest.raises(RawInputError, match="boolean"):
        encode_raw_records(
            [{"Age": True, "Income": 1.0, "Education": "PhD"}], **common, allow_missing_numeric=True
        )
    # DataFrame input works the same way.
    pdf = pd.DataFrame(records)
    numeric_df, categorical_df = encode_raw_records(pdf, **common, allow_missing_numeric=True)
    assert torch.equal(numeric_df.isnan(), torch.tensor(numeric.isnan()))
    assert torch.equal(categorical_df, categorical)


def test_loan_default_scorer_rejects_nonfinite_numeric_inputs():
    scorer = _make_scorer(
        ohe_matrix=torch.eye(2, dtype=torch.float64),
        ohe_offsets=[0],
        ohe_dims=[2],
        numeric_mean=torch.zeros(1, dtype=torch.float64),
        numeric_std=torch.ones(1, dtype=torch.float64),
        use_scaler=False,
        linear_weights=torch.ones(3, dtype=torch.float64),
        linear_intercept=0.0,
    )
    categorical = torch.tensor([[0], [1], [0]], dtype=torch.long)
    good = scorer(torch.tensor([[0.5], [1.5], [-0.5]], dtype=torch.float64), categorical)
    assert torch.isfinite(good).all()
    with pytest.raises(RuntimeError, match="non-finite"):
        scorer(torch.tensor([[float("nan")], [1.0], [2.0]], dtype=torch.float64), categorical)
    with pytest.raises(RuntimeError, match="non-finite"):
        scorer(torch.tensor([[float("inf")], [1.0], [2.0]], dtype=torch.float64), categorical)


def test_artifact_mode_resolves_metadata_and_rejects_denied_columns(tmp_path, spark, valid_loan_df):
    base = load_config()
    artifact_path = tmp_path / "task2_features.parquet"
    artifact = valid_loan_df.copy()
    artifact["LoanID"] = [f"ART{i:05d}" for i in range(len(artifact))]
    artifact["Default"] = [1 if index % 5 == 0 else 0 for index in range(len(artifact))]
    artifact["team_score"] = np.linspace(0.0, 1.0, len(artifact))
    artifact["team_segment"] = ["A" if index % 2 == 0 else "B" for index in range(len(artifact))]
    spark.createDataFrame(artifact).write.mode("overwrite").parquet(str(artifact_path))

    cfg = _tmp_cfg(tmp_path, base, source="artifact", artifact_path=artifact_path)
    inputs = load_feature_inputs(spark, cfg)
    assert inputs.source == "artifact"
    assert "team_score" in inputs.numeric_cols
    assert "team_segment" in inputs.categorical_cols
    assert "LoanID" not in inputs.feature_cols and "Default" not in inputs.feature_cols
    metadata = resolved_feature_metadata(inputs)
    assert metadata["artifact"]["sha256"] == file_sha256(artifact_path)
    assert metadata["numeric_cols"] == list(inputs.numeric_cols)
    assert metadata["categorical_cols"] == list(inputs.categorical_cols)

    # Artifact mode resolves features and persists artifact sha256 in split_summary.json.
    summary = split_and_save(cfg, spark)["summary"]
    saved = json.loads((cfg.paths.processed_dir / "splits" / "split_summary.json").read_text(encoding="utf-8"))
    assert saved["features"]["artifact"]["sha256"] == file_sha256(artifact_path)
    assert saved["features"]["numeric_cols"] == list(inputs.numeric_cols)
    assert saved["features"]["categorical_cols"] == list(inputs.categorical_cols)
    assert summary["features"]["source"] == "artifact"

    # Denied columns (label/target/prediction/probability/weight) are rejected clearly.
    for denied_name, value in (
        ("prediction", 1),
        ("probability_raw", 0.5),
        ("class_weight", 1.0),
        ("target", 0),
    ):
        bad = artifact.copy()
        bad[denied_name] = value
        bad_path = tmp_path / f"bad_{denied_name}.parquet"
        spark.createDataFrame(bad).write.mode("overwrite").parquet(str(bad_path))
        bad_cfg = replace(
            cfg,
            input=replace(cfg.input, artifact_path=bad_path),
        )
        with pytest.raises(FeatureError, match="cannot be used as a model feature"):
            load_feature_inputs(spark, bad_cfg)
