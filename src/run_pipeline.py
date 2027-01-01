"""CLI orchestrator for the loan-default pipeline.

Usage (from the repository root, inside the project venv):

    python -m src.run_pipeline clean      # raw CSV -> cleaned Parquet + manifest
    python -m src.run_pipeline profile    # data profile JSON
    python -m src.run_pipeline eda        # figures, statistical tests, insights, descriptive shortlist
    python -m src.run_pipeline split      # stratified 70/15/15 split
    python -m src.run_pipeline model      # fold-local CV -> frozen Model A -> policy -> sealed Test
    python -m src.run_pipeline ablate     # Train-CV feature ablation (original vs +5 engineered)
    python -m src.run_pipeline model --reuse-cv   # DEVELOPMENT ONLY: reuse champion if fingerprint matches
    python -m src.run_pipeline export     # Model A Spark bundle + optional TorchScript model.pt
    python -m src.run_pipeline all        # clean + profile + eda + split + model + export

Official deployment artifact: models/loan_default_pipeline (Spark PipelineModel)
plus models/policy.json, models/artifact_manifest.json and
models/model_vocabulary.json. model.pt is an optional CPU scorer (LR only,
raw-input adapter, finite parity gate).
"""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .eda import run_eda, run_profile
from .cleaning import clean

_COMMANDS = {
    "clean": "normalize/validate/deduplicate, fail-fast missingness check, write Parquet",
    "profile": "profile the cleaned dataset into outputs/tables/data_profile.json",
    "eda": "run the full EDA (figures, tests, insights, descriptive-only feature shortlist)",
    "split": "stratified 70/15/15 train/validation/test split",
    "model": "fold-local CV, frozen Model A, validation policy and sealed test evaluation",
    "ablate": "Train-CV feature ablation: original features vs +5 engineered features",
    "export": "write artifact bundle; export frozen Model A (LR only) to optional TorchScript model.pt",
    "all": "clean + profile + eda + split + model + export",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.run_pipeline",
        description="Loan default prediction pipeline (scope 3 & 4).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for command, help_text in _COMMANDS.items():
        child = sub.add_parser(command, help=help_text)
        if command == "model":
            child.add_argument(
                "--reuse-cv",
                action="store_true",
                help=(
                    "DEVELOPMENT ONLY: reuse outputs/metrics/champion.json when its CV "
                    "fingerprint matches the current config/data/split; refuses stale reuse. "
                    "Final/nightly runs must omit this flag."
                ),
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config()
    results: dict[str, object] = {}

    spark = None
    if args.command in ("split", "model", "ablate", "export", "all"):
        from .spark import build_spark

        spark = build_spark(cfg)

    try:
        if args.command in ("clean", "all"):
            results["clean"] = clean(cfg)
        if args.command in ("profile", "all"):
            results["profile"] = run_profile(cfg)
        if args.command in ("eda", "all"):
            results["eda"] = run_eda(cfg)
        if args.command in ("split", "all"):
            from .splitting import split_and_save

            results["split"] = split_and_save(cfg, spark)
        if args.command in ("model", "all"):
            from .training import run_modeling

            results["model"] = run_modeling(cfg, spark, reuse_cv=getattr(args, "reuse_cv", False))
        if args.command == "ablate":
            from .splitting import load_splits
            from .training import _feature_inputs_for_modeling, run_feature_ablation

            champion_path = cfg.paths.metrics_dir / "champion.json"
            if not champion_path.exists():
                raise FileNotFoundError(
                    f"{champion_path} not found; run `python -m src.run_pipeline model` first"
                )
            champion = json.loads(champion_path.read_text(encoding="utf-8"))
            splits = load_splits(cfg, spark)
            inputs = _feature_inputs_for_modeling(cfg, spark, splits)
            train_df = splits["train"].cache()
            try:
                results["ablation"] = run_feature_ablation(cfg, inputs, champion, train_df)
            finally:
                train_df.unpersist()
        if args.command in ("export", "all"):
            from .export_torch import export_model

            results["export"] = export_model(cfg, spark)
    finally:
        if spark is not None:
            spark.stop()

    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
