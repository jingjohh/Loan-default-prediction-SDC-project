"""CLI orchestrator for the loan-default pipeline.

Usage (from the repository root, inside the project venv):

    python -m src.run_pipeline clean      # raw CSV -> cleaned Parquet + manifest
    python -m src.run_pipeline profile    # data profile JSON
    python -m src.run_pipeline eda        # figures, statistical tests, insights, shortlist
    python -m src.run_pipeline split      # stratified 70/15/15 split
    python -m src.run_pipeline model      # CV comparison, selection, refit, test evaluation
    python -m src.run_pipeline model --reuse-cv   # reuse the champion (hotfix loop)
    python -m src.run_pipeline export     # champion pipeline -> TorchScript model.pt
    python -m src.run_pipeline all        # every stage in order
"""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .eda import run_eda, run_profile
from .preprocessing import clean

_COMMANDS = {
    "clean": "normalize/validate/deduplicate/impute and write Parquet",
    "profile": "profile the cleaned dataset into outputs/tables/data_profile.json",
    "eda": "run the full EDA (figures, tests, insights, feature shortlist)",
    "split": "stratified 70/15/15 train/validation/test split",
    "model": "model comparison, champion refit and sealed test evaluation",
    "export": "export the champion pipeline to a TorchScript .pt model",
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
                help="reuse the champion from outputs/metrics/champion.json instead of re-running CV",
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config()
    results: dict[str, object] = {}

    spark = None
    if args.command in ("split", "model", "export", "all"):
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
