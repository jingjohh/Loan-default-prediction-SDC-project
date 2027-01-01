"""Export the champion Spark pipeline to TorchScript (optional CPU artifact).

The exported module contains the whole scoring path for a logistic-regression
classifier: Task-2 feature engineering (when the merged team pipeline is used),
imputation, categorical encoding (index -> one-hot, drop-last), numeric scaling,
feature assembly and the linear classifier itself.

Official deployment artifact is the Spark PipelineModel plus policy.json. The
TorchScript artifact is an optional CPU scorer with a raw-input adapter:
raw records go through the same text canonicalization / vocabulary mapping as
the cleaning contract, missing numerics are imputed / rejected according to the
fitted pipeline, and only finite probabilities are ever returned.

Scope limits (explicit ExportError):
  * only logistic-regression pipelines (tree/gbt/rf/dt export is unsupported);
  * only named-column pipelines (preassembled vector artifact mode is unsupported).

The parity fixture is drawn from the Validation split (never the sealed Test
split). Parity checks reject any NaN/inf value on either side.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch

try:  # some torch builds (e.g. 2.16 CPU here) do not re-export script from torch.jit
    from torch.jit import script as jit_script
except ImportError:  # pragma: no cover - compatibility path
    from torch.jit._script import script as jit_script

from pyspark.ml import PipelineModel
from pyspark.ml.classification import (
    DecisionTreeClassificationModel,
    GBTClassificationModel,
    LogisticRegressionModel,
    RandomForestClassificationModel,
)
from pyspark.ml.feature import (
    ImputerModel,
    OneHotEncoderModel,
    SQLTransformer,
    StandardScalerModel,
    StringIndexerModel,
    VectorAssembler,
)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import decision_policy
from .artifact_bundle import (
    MANIFEST_FILE,
    POLICY_FILE,
    SCHEMA_VERSION,
    VOCABULARY_FILE,
    load_manifest,
    load_policy,
    manifest_fingerprint,
    policy_body_sha256,
    read_json,
    sha256_json,
    update_manifest,
    validate_manifest,
    write_json,
)
from .config import AppConfig

PARITY_TOLERANCE = 1e-6
EXPORT_PARITY_SAMPLE = 2000
EXPORT_FIXTURE_SPLIT = "validation"

TORCH_SUPPORTED_CLASSIFIERS = ("LogisticRegression",)
UNSUPPORTED_MODES = ["torch_tree_export", "artifact_vector_export"]


class ExportError(RuntimeError):
    """Raised when the champion pipeline cannot be exported faithfully."""


class RawInputError(ValueError):
    """Raised when raw input records violate the scoring contract."""


def _jit_load(path: str | Path):
    try:
        return torch.jit.load(str(path), map_location="cpu")
    except AttributeError:  # some builds do not re-export load from torch.jit
        from torch.jit._serialization import load

        return load(str(path), map_location="cpu")


# ---------------------------------------------------------------------------
# Finiteness / parity gates
# ---------------------------------------------------------------------------


def require_finite(values: Any, name: str) -> np.ndarray:
    """Return a float64 array, raising ExportError when empty or non-finite."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ExportError(f"{name} is empty; parity cannot be verified")
    if not np.isfinite(array).all():
        bad = int(np.count_nonzero(~np.isfinite(array)))
        raise ExportError(f"{name} contains {bad} non-finite value(s); parity gate refuses to pass")
    return array


def assert_finite_parity(
    reference: Any,
    candidate: Any,
    tolerance: float,
    label: str,
) -> float:
    """Fail-closed parity gate: both sides finite, same shape, delta <= tolerance."""
    ref = require_finite(reference, f"Spark {label}")
    cand = require_finite(candidate, f"Torch {label}")
    if ref.shape != cand.shape:
        raise ExportError(f"{label} parity shape mismatch: {ref.shape} vs {cand.shape}")
    delta = np.abs(ref - cand)
    if not np.isfinite(delta).all():
        raise ExportError(f"{label} parity delta contains non-finite values")
    max_delta = float(np.max(delta))
    if not math.isfinite(max_delta) or max_delta > tolerance:
        raise ExportError(
            f"{label} parity gate failed: max |delta| = {max_delta:.3e} > {tolerance:g}"
        )
    return max_delta


def assert_finite_residual(residual: float, tolerance: float, label: str) -> None:
    """Fail-closed scalar residual gate (tree mapping / calibration checks)."""
    value = float(residual)
    if not math.isfinite(value) or abs(value) > tolerance:
        raise ExportError(f"{label} failed: residual {value!r} exceeds tolerance {tolerance:g}")


# ---------------------------------------------------------------------------
# TorchScript scoring module
# ---------------------------------------------------------------------------


class LoanDefaultScorer(torch.nn.Module):
    """Preprocessing + linear/tree classifier in a single TorchScript module."""

    n_cat: int
    ohe_offsets: List[int]
    ohe_dims: List[int]
    use_scaler: bool
    is_linear: bool
    sum_trees: bool
    apply_sigmoid: bool
    max_depth: int
    n_trees: int
    prob_scale: float
    prob_bias: float
    tree_init: float
    apply_platt: bool
    platt_scale: float
    platt_bias: float
    apply_team_features: bool
    apply_imputation: bool
    team_threshold: float
    col_age: int
    col_income: int
    col_loan: int
    col_months: int
    col_rate: int
    col_term: int
    col_dti: int

    def __init__(
        self,
        ohe_matrix: torch.Tensor,
        ohe_offsets: List[int],
        ohe_dims: List[int],
        numeric_mean: torch.Tensor,
        numeric_std: torch.Tensor,
        use_scaler: bool,
        is_linear: bool,
        linear_weights: torch.Tensor,
        linear_intercept: float,
        tree_feature: torch.Tensor,
        tree_threshold: torch.Tensor,
        tree_left: torch.Tensor,
        tree_right: torch.Tensor,
        tree_value: torch.Tensor,
        tree_root: torch.Tensor,
        sum_trees: bool,
        apply_sigmoid: bool,
        max_depth: int,
        tree_init: float,
        prob_scale: float,
        prob_bias: float,
        apply_platt: bool = False,
        platt_scale: float = 1.0,
        platt_bias: float = 0.0,
        apply_team_features: bool = False,
        team_threshold: float = 0.0,
        impute_medians: torch.Tensor | None = None,
        apply_imputation: bool = False,
        col_age: int = 0,
        col_income: int = 1,
        col_loan: int = 2,
        col_months: int = 4,
        col_rate: int = 6,
        col_term: int = 7,
        col_dti: int = 8,
    ) -> None:
        super().__init__()
        self.n_cat = len(ohe_offsets)
        self.ohe_offsets = ohe_offsets
        self.ohe_dims = ohe_dims
        self.use_scaler = use_scaler
        self.is_linear = is_linear
        self.sum_trees = sum_trees
        self.apply_sigmoid = apply_sigmoid
        self.max_depth = max_depth
        self.n_trees = int(tree_root.numel())
        self.tree_init = tree_init
        self.prob_scale = prob_scale
        self.prob_bias = prob_bias
        self.apply_platt = apply_platt
        self.platt_scale = platt_scale
        self.platt_bias = platt_bias
        self.apply_team_features = apply_team_features
        self.apply_imputation = apply_imputation
        self.team_threshold = team_threshold
        self.col_age = col_age
        self.col_income = col_income
        self.col_loan = col_loan
        self.col_months = col_months
        self.col_rate = col_rate
        self.col_term = col_term
        self.col_dti = col_dti

        self.register_buffer("ohe_matrix", ohe_matrix)
        self.register_buffer("numeric_mean", numeric_mean)
        self.register_buffer("numeric_std", numeric_std)
        self.register_buffer(
            "impute_medians", impute_medians if impute_medians is not None else torch.zeros(1, dtype=torch.float64)
        )
        self.register_buffer("linear_weights", linear_weights)
        self.register_buffer("tree_feature", tree_feature)
        self.register_buffer("tree_threshold", tree_threshold)
        self.register_buffer("tree_left", tree_left)
        self.register_buffer("tree_right", tree_right)
        self.register_buffer("tree_value", tree_value)
        self.register_buffer("tree_root", tree_root)
        self.linear_intercept = float(linear_intercept)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        if self.apply_team_features:
            # Merged Task-2 SQLTransformer features, in ENGINEERED_COLS order.
            income = numeric[:, self.col_income]
            loan = numeric[:, self.col_loan]
            months = numeric[:, self.col_months]
            age = numeric[:, self.col_age]
            rate = numeric[:, self.col_rate]
            term = numeric[:, self.col_term]
            dti = numeric[:, self.col_dti]

            nan_like = torch.full_like(income, float("nan"))
            income_ok = income > 0
            safe_income = torch.where(income_ok, income, torch.ones_like(income))
            loan_to_income = torch.where(income_ok, loan / safe_income, nan_like)

            monthly_rate = rate / 1200.0
            rate_ok = monthly_rate > 0
            safe_rate = torch.where(rate_ok, monthly_rate, torch.ones_like(monthly_rate))
            term_ok = term > 0
            safe_term = torch.where(term_ok, term, torch.ones_like(term))
            amortized = loan * safe_rate / (1.0 - torch.pow(1.0 + safe_rate, -safe_term))
            payment = torch.where(rate_ok, amortized, loan / safe_term)
            payment = torch.where(term_ok, payment, nan_like)
            monthly_payment_ratio = torch.where(
                income_ok & term_ok, payment / (safe_income / 12.0), nan_like
            )

            low_income = torch.where(
                income < self.team_threshold, torch.ones_like(income), torch.zeros_like(income)
            )
            # Spark SQL: NULL -> NULL; in torch a missing Income arrives as NaN.
            low_income_flag = torch.where(torch.isnan(income), nan_like, low_income)

            age_ok = age > 0
            safe_age = torch.where(age_ok, age, torch.ones_like(age))
            employment_ratio = torch.where(age_ok, months / (safe_age * 12.0), nan_like)

            estimated_annual_debt_payment = dti * income

            engineered = torch.stack(
                [
                    loan_to_income,
                    monthly_payment_ratio,
                    low_income_flag,
                    employment_ratio,
                    estimated_annual_debt_payment,
                ],
                dim=1,
            )
            numeric = torch.cat([numeric, engineered], 1)

        if self.apply_imputation:
            numeric = torch.where(
                torch.isnan(numeric), self.impute_medians.expand(numeric.size(0), -1), numeric
            )

        if not bool(torch.isfinite(numeric).all()):
            raise RuntimeError("LoanDefaultScorer received non-finite numeric features")

        if self.use_scaler:
            numeric = (numeric - self.numeric_mean) / self.numeric_std
        blocks = torch.jit.annotate(List[torch.Tensor], [numeric])
        for index in range(self.n_cat):
            row = categorical[:, index] + self.ohe_offsets[index]
            block = self.ohe_matrix.index_select(0, row).narrow(1, 0, self.ohe_dims[index])
            blocks.append(block)
        features = torch.cat(blocks, 1)

        if self.is_linear:
            margin = (features * self.linear_weights).sum(1) + self.linear_intercept
            output = torch.sigmoid(self.prob_scale * margin + self.prob_bias)
        else:
            node = self.tree_root.expand(features.size(0), self.n_trees)
            for _ in range(self.max_depth):
                feature = torch.gather(self.tree_feature, 0, node)
                threshold = torch.gather(self.tree_threshold, 0, node)
                value = torch.gather(features, 1, feature)
                go_left = value <= threshold
                left = torch.gather(self.tree_left, 0, node)
                right = torch.gather(self.tree_right, 0, node)
                node = torch.where(go_left, left, right)
            leaf = torch.gather(self.tree_value, 0, node)
            if self.sum_trees:
                score = leaf.sum(1) + self.tree_init
            else:
                score = leaf.mean(1)
            if self.apply_sigmoid:
                output = torch.sigmoid(self.prob_scale * score + self.prob_bias)
            else:
                output = score
        if self.apply_platt:
            output = output.clamp(1e-7, 1 - 1e-7)
            output = torch.sigmoid(self.platt_scale * torch.log(output / (1 - output)) + self.platt_bias)
        if not bool(torch.isfinite(output).all()):
            raise RuntimeError("LoanDefaultScorer produced non-finite probabilities")
        return output


# ---------------------------------------------------------------------------
# Spark parameter extraction
# ---------------------------------------------------------------------------


def _java_list(collection) -> list:
    """Convert a py4j Java array/collection to a Python list."""
    try:
        return [collection[i] for i in range(len(collection))]
    except TypeError:
        return list(collection)


def _categorical_rule(split) -> tuple[float, bool]:
    """Convert a categorical split on a binary (one-hot) feature to ``x <= t``.

    One-hot encoded features only take values {0, 1}, so a subset test on the
    left categories is equivalent to a threshold rule, optionally with the two
    children swapped.

    Returns (threshold, swap_children).
    """
    left = {float(value) for value in split.leftCategories()}
    if not left <= {0.0, 1.0}:
        raise ExportError(f"categorical split on non-binary feature {split.featureIndex()}: {sorted(left)}")
    if left == {0.0, 1.0}:
        return float("inf"), False  # always left
    if left == {1.0}:
        return 0.0, True  # x == 1 -> left, realized as (x <= 0 -> right)
    if left == {0.0}:
        return 0.0, False  # x == 0 -> left
    return float("-inf"), False  # empty subset -> always right


def _extract_tree(root, arrays: dict[str, list], use_impurity_stats: bool, depth: int = 0) -> tuple[int, int]:
    """Flatten one tree into parallel arrays (recursive DFS)."""
    index = len(arrays["feature"])
    arrays["feature"].append(0)  # leaves (and never-read slots) must still index a valid feature
    arrays["threshold"].append(0.0)
    arrays["left"].append(index)
    arrays["right"].append(index)
    arrays["value"].append(0.0)

    if root.getClass().getName().endswith("LeafNode"):
        if use_impurity_stats:
            counts = [float(value) for value in root.impurityStats().stats()]
            total = sum(counts)
            arrays["value"][index] = counts[1] / total if total else 0.0
        else:
            arrays["value"][index] = float(root.prediction())
        return index, depth

    split = root.split()
    class_name = split.getClass().getName()
    if class_name.endswith("ContinuousSplit"):
        threshold, swap = float(split.threshold()), False
    elif class_name.endswith("CategoricalSplit"):
        threshold, swap = _categorical_rule(split)
    else:
        raise ExportError(f"unsupported split type {class_name}")
    arrays["feature"][index] = int(split.featureIndex())
    arrays["threshold"][index] = threshold
    left_index, left_depth = _extract_tree(root.leftChild(), arrays, use_impurity_stats, depth + 1)
    right_index, right_depth = _extract_tree(root.rightChild(), arrays, use_impurity_stats, depth + 1)
    if swap:
        left_index, right_index = right_index, left_index
    arrays["left"][index] = left_index
    arrays["right"][index] = right_index
    return index, max(left_depth, right_depth)


def _tree_tensors(trees: list, weights: list[float] | None = None, use_impurity_stats: bool = False) -> dict[str, Any]:
    per_tree = []
    max_depth = 0
    for tree_index, tree in enumerate(trees):
        arrays = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}
        _, depth = _extract_tree(tree.rootNode(), arrays, use_impurity_stats)
        max_depth = max(max_depth, depth)
        if weights is not None:
            arrays["value"] = [value * weights[tree_index] for value in arrays["value"]]
        per_tree.append(arrays)

    max_nodes = max(len(arrays["feature"]) for arrays in per_tree)
    n_trees = len(per_tree)
    tensors = {
        key: np.zeros((max_nodes, n_trees), dtype=dtype)
        for key, dtype in (
            ("feature", np.int64),
            ("threshold", np.float64),
            ("left", np.int64),
            ("right", np.int64),
            ("value", np.float64),
        )
    }
    for tree_index, arrays in enumerate(per_tree):
        n = len(arrays["feature"])
        for key in tensors:
            tensors[key][:n, tree_index] = arrays[key]
        for node in range(n, max_nodes):
            tensors["feature"][node, tree_index] = 0
            tensors["threshold"][node, tree_index] = np.inf
            tensors["left"][node, tree_index] = node
            tensors["right"][node, tree_index] = node
            tensors["value"][node, tree_index] = 0.0
    return {
        "feature": torch.tensor(tensors["feature"]),
        "threshold": torch.tensor(tensors["threshold"]),
        "left": torch.tensor(tensors["left"]),
        "right": torch.tensor(tensors["right"]),
        "value": torch.tensor(tensors["value"]),
        "root": torch.zeros((1, n_trees), dtype=torch.long),
        "max_depth": max_depth + 1,
        "n_trees": n_trees,
    }


def _extract_preprocessing(pipeline: PipelineModel) -> dict[str, Any]:
    indexers: list[StringIndexerModel] = []
    encoders: list[OneHotEncoderModel] = []
    assemblers: list[VectorAssembler] = []
    scaler: StandardScalerModel | None = None
    sql_transformer: SQLTransformer | None = None
    imputer: ImputerModel | None = None
    for stage in pipeline.stages[:-1]:
        if isinstance(stage, StringIndexerModel):
            indexers.append(stage)
        elif isinstance(stage, OneHotEncoderModel):
            encoders.append(stage)
        elif isinstance(stage, StandardScalerModel):
            scaler = stage
        elif isinstance(stage, VectorAssembler):
            assemblers.append(stage)
        elif isinstance(stage, SQLTransformer):
            sql_transformer = stage
        elif isinstance(stage, ImputerModel):
            imputer = stage
    final_assembler = next((a for a in assemblers if a.getOutputCol() == "features"), None)
    if final_assembler is None:
        raise ExportError(
            "Torch export requires a named-column pipeline ending in a VectorAssembler that "
            "produces 'features'; preassembled vector artifact mode is unsupported "
            "(use the Spark PipelineModel artifact instead)"
        )

    if scaler is not None:
        numeric_assembler = next((a for a in assemblers if a.getOutputCol() == scaler.getInputCol()), None)
        if numeric_assembler is None:
            raise ExportError("scaler input assembler not found")
        numeric_cols = list(numeric_assembler.getInputCols())
    else:
        ohe_outputs = {encoder.getOutputCol() for encoder in encoders}
        numeric_cols = [column for column in final_assembler.getInputCols() if column not in ohe_outputs]

    return {
        "indexers": indexers,
        "encoders": encoders,
        "scaler": scaler,
        "assembler": final_assembler,
        "numeric_cols": numeric_cols,
        "sql_transformer": sql_transformer,
        "imputer": imputer,
    }


def _indexer_vocabularies(indexers: list[StringIndexerModel]) -> list[tuple[str, list[str]]]:
    """Flatten single- or multi-column StringIndexers into (inputCol, labels) pairs."""
    pairs: list[tuple[str, list[str]]] = []
    for indexer in indexers:
        # Single-column indexers do not set the multi-column params at all, so
        # isSet must be checked before reading them (getInputCols would raise).
        if indexer.isSet(indexer.getParam("inputCols")):
            pairs.extend((column, list(labels)) for column, labels in zip(indexer.getInputCols(), indexer.labelsArray))
        else:
            pairs.append((indexer.getInputCol(), list(indexer.labels)))
    return pairs


def _encoder_outputs(encoders: list[OneHotEncoderModel]) -> list[str]:
    outputs: list[str] = []
    for encoder in encoders:
        if encoder.isSet(encoder.getParam("outputCols")):
            outputs.extend(encoder.getOutputCols())
        else:
            outputs.append(encoder.getOutputCol())
    return outputs


def _build_ohe_tables(
    indexers: list[StringIndexerModel],
    encoders: list[OneHotEncoderModel],
    features_metadata: dict,
) -> tuple[torch.Tensor, list[int], list[int], list[list[str]]]:
    """Reconstruct each one-hot block from the assembler's output metadata."""
    attrs = features_metadata.get("ml_attr", {}).get("attrs", {})
    flat = [entry for entries in attrs.values() for entry in entries]
    vocab_pairs = _indexer_vocabularies(indexers)
    ohe_outputs = _encoder_outputs(encoders)
    if len(vocab_pairs) != len(ohe_outputs):
        raise ExportError(
            f"mismatched categorical columns: {len(vocab_pairs)} indexers vs {len(ohe_outputs)} one-hot outputs"
        )

    offsets, dims, vocabularies = [], [], []
    blocks = []
    row_offset = 0
    for (_, labels), ohe_output in zip(vocab_pairs, ohe_outputs):
        labels = list(labels)
        vocabularies.append(labels)
        prefix = f"{ohe_output}_"
        entries = sorted(
            (entry for entry in flat if str(entry["name"]).startswith(prefix)), key=lambda entry: entry["idx"]
        )
        slot_of = {str(entry["name"])[len(prefix):]: position for position, entry in enumerate(entries)}
        out_dim = len(entries)
        if out_dim <= 0:
            raise ExportError(f"no one-hot slots found for {ohe_output!r}")
        unknown_slots = [position for suffix, position in slot_of.items() if suffix.endswith("unknown")]
        offsets.append(row_offset)
        row_offset += len(labels) + 1
        dims.append(out_dim)
        rows = []
        for code in range(len(labels) + 1):  # 0..k-1 known, k = 'keep' invalid code
            row = np.zeros(out_dim, dtype=np.float32)
            if code < len(labels):
                position = slot_of.get(labels[code])
            else:
                position = unknown_slots[0] if unknown_slots else None
            if position is not None:
                row[position] = 1.0
            rows.append(row)
        blocks.append(np.vstack(rows))
    max_dim = max(block.shape[1] for block in blocks)
    padded = [
        np.pad(block, ((0, 0), (0, max_dim - block.shape[1]))) if block.shape[1] < max_dim else block
        for block in blocks
    ]
    matrix = torch.tensor(np.vstack(padded), dtype=torch.float64)
    return matrix, offsets, dims, vocabularies


# ---------------------------------------------------------------------------
# Raw-input adapter and vocabulary schema v2
# ---------------------------------------------------------------------------


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return False
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):  # pragma: no cover - exotic scalar
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _clean_text(value: str, rules: dict[str, Any]) -> str:
    text = value
    text_rules = rules.get("text", {}) if isinstance(rules, dict) else {}
    for bad, good in (text_rules.get("apostrophe_map") or {}).items():
        text = text.replace(bad, good)
    return " ".join(text.split())


def encode_raw_records(
    records: Iterable[dict[str, Any]] | pd.DataFrame,
    *,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    vocabularies: dict[str, Sequence[str]],
    normalization: dict[str, Any] | None = None,
    allow_missing_numeric: bool | None = None,
    imputer_medians: dict[str, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode raw records exactly like the cleaning contract + Spark pipeline.

    * text values are cleaned (apostrophe/whitespace) and mapped to the
      canonical vocabulary spelling before the StringIndexer lookup;
    * null or unseen categorical values map to the explicit unknown code
      `len(vocabulary)` (Spark handleInvalid="keep");
    * missing numeric values become NaN (imputed by the module when the fitted
      pipeline has an Imputer) and are rejected otherwise;
    * +/-inf or unparseable numerics are rejected.
    """
    if isinstance(records, pd.DataFrame):
        rows = records.to_dict(orient="records")
    else:
        rows = [dict(record) for record in records]
    if not rows:
        raise RawInputError("no raw records supplied")

    rules = normalization or {}
    canonical_maps = rules.get("canonical_vocabularies", {}) if isinstance(rules, dict) else {}
    if allow_missing_numeric is None:
        allow_missing_numeric = imputer_medians is not None

    numeric_values: list[list[float]] = []
    categorical_codes: list[list[int]] = []
    missing_columns: set[str] = set()

    for row_number, row in enumerate(rows):
        if not isinstance(row, dict):
            raise RawInputError(f"record {row_number} is not a mapping")
        numeric_row: list[float] = []
        for column in numeric_cols:
            if column not in row:
                missing_columns.add(column)
                numeric_row.append(float("nan"))
                continue
            value = row[column]
            if _is_missing_value(value):
                if not allow_missing_numeric:
                    raise RawInputError(
                        f"record {row_number}: numeric column {column!r} is missing and the fitted "
                        "pipeline has no imputation stage"
                    )
                numeric_row.append(float("nan"))
                continue
            if isinstance(value, bool):
                raise RawInputError(f"record {row_number}: numeric column {column!r} got a boolean")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise RawInputError(
                    f"record {row_number}: numeric column {column!r} could not be parsed: {value!r}"
                ) from exc
            if not math.isfinite(number):
                raise RawInputError(
                    f"record {row_number}: numeric column {column!r} must be finite, got {value!r}"
                )
            numeric_row.append(number)
        numeric_values.append(numeric_row)

        code_row: list[int] = []
        for column in categorical_cols:
            if column not in row:
                missing_columns.add(column)
                code_row.append(len(vocabularies.get(column, [])))
                continue
            labels = list(vocabularies.get(column, []))
            value = row[column]
            if _is_missing_value(value):
                code_row.append(len(labels))
                continue
            text = _clean_text(str(value), rules)
            column_map = canonical_maps.get(column) or {}
            canonical = column_map.get(text.casefold(), text) if isinstance(column_map, dict) else text
            if canonical in labels:
                code_row.append(labels.index(canonical))
            else:
                code_row.append(len(labels))
        categorical_codes.append(code_row)

    if missing_columns:
        raise RawInputError(f"raw records are missing required columns: {sorted(missing_columns)}")

    numeric_tensor = torch.tensor(numeric_values, dtype=torch.float64)
    categorical_tensor = torch.tensor(categorical_codes, dtype=torch.long)
    return numeric_tensor, categorical_tensor


def validate_vocabulary(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a schema-v2 model_vocabulary.json payload."""
    if not isinstance(payload, dict):
        raise ValueError("model vocabulary must be a JSON object")
    required = (
        "schema_version",
        "numeric_cols",
        "categorical_cols",
        "vocabularies",
        "normalization",
        "unknown_category_policy",
        "unknown_codes",
        "threshold_raw",
        "threshold_calibrated",
        "artifact_fingerprint",
        "model_version",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"model vocabulary is missing required keys: {missing}")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported vocabulary schema_version {payload['schema_version']!r}; expected {SCHEMA_VERSION!r}"
        )
    if not isinstance(payload["numeric_cols"], list) or not isinstance(payload["categorical_cols"], list):
        raise ValueError("numeric_cols and categorical_cols must be lists")
    if set(payload["numeric_cols"]) & set(payload["categorical_cols"]):
        raise ValueError("numeric_cols and categorical_cols overlap in vocabulary")
    vocabularies = payload["vocabularies"]
    if not isinstance(vocabularies, dict) or set(vocabularies) != set(payload["categorical_cols"]):
        raise ValueError("vocabulary entries must cover every categorical column")
    unknown_codes = payload["unknown_codes"]
    if not isinstance(unknown_codes, dict) or set(unknown_codes) != set(payload["categorical_cols"]):
        raise ValueError("unknown_codes must cover every categorical column")
    for column, labels in vocabularies.items():
        if int(unknown_codes[column]) != len(labels):
            raise ValueError(f"unknown_codes[{column!r}] must equal len(vocabulary)")
    raw_threshold = float(payload["threshold_raw"])
    calibrated_threshold = float(payload["threshold_calibrated"])
    if not math.isfinite(raw_threshold) or not math.isfinite(calibrated_threshold):
        raise ValueError("vocabulary thresholds must be finite")
    platt = payload.get("platt")
    if platt is not None:
        validated = decision_policy.validate_platt(platt)
        expected = decision_policy.platt_threshold(raw_threshold, validated)
        if not math.isclose(calibrated_threshold, expected, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("vocabulary threshold_calibrated does not match Platt transform")
    policy = payload.get("policy")
    if policy is not None:
        decision_policy.validate_policy(policy)
        if not math.isclose(float(policy["threshold_raw"]), raw_threshold, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("vocabulary threshold_raw disagrees with policy")
    return payload


class RawTorchScorer:
    """Self-contained raw-input scorer for the exported TorchScript artifact."""

    def __init__(
        self,
        model_path: str | Path,
        vocabulary_path: str | Path,
        policy_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.vocabulary_path = Path(vocabulary_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Torch model not found at {self.model_path}")
        if not self.vocabulary_path.exists():
            raise FileNotFoundError(f"model vocabulary not found at {self.vocabulary_path}")
        vocabulary = validate_vocabulary(read_json(self.vocabulary_path))
        self.vocabulary = vocabulary
        self.policy = None
        manifest = None
        if manifest_path is not None:
            manifest = load_manifest(manifest_path, require_export=True)
            if manifest["artifact_fingerprint"] != vocabulary["artifact_fingerprint"]:
                raise ValueError("vocabulary artifact_fingerprint disagrees with manifest")
            if manifest["model_version"] != vocabulary["model_version"]:
                raise ValueError("vocabulary model_version disagrees with manifest")
            if manifest["vocabularies"] != vocabulary["vocabularies"]:
                raise ValueError("vocabulary entries disagree with manifest")
            if not math.isclose(
                float(manifest["threshold_raw"]), float(vocabulary["threshold_raw"]), rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError("vocabulary threshold_raw disagrees with manifest")
        if policy_path is not None:
            policy = load_policy(policy_path)
            self.policy = policy
            if not math.isclose(
                float(policy["threshold_raw"]), float(vocabulary["threshold_raw"]), rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError("vocabulary threshold_raw disagrees with policy.json")
            if manifest is not None:
                if manifest.get("artifact_fingerprint") != policy.get("artifact_fingerprint"):
                    raise ValueError("policy.json artifact_fingerprint disagrees with manifest")
                if manifest.get("policy_sha256") != policy_body_sha256(policy):
                    raise ValueError("manifest policy_sha256 disagrees with policy.json body")
        if vocabulary.get("policy") is not None and self.policy is None:
            self.policy = decision_policy.validate_policy(vocabulary["policy"])
        if self.policy is None:
            # Minimal policy for threshold/decision only.
            self.policy = decision_policy.validate_policy(
                {
                    "policy_version": decision_policy.POLICY_VERSION,
                    "policy_name": "exported_threshold",
                    "decision_rule": decision_policy.DECISION_RULE,
                    "decision_threshold_space": decision_policy.DECISION_THRESHOLD_SPACE,
                    "threshold_raw": float(vocabulary["threshold_raw"]),
                    "threshold_calibrated": float(vocabulary["threshold_calibrated"]),
                    "calibration": (
                        {"platt": decision_policy.validate_platt(vocabulary.get("platt"))}
                        if vocabulary.get("platt") is not None
                        else None
                    ),
                }
            )
        self.module = _jit_load(self.model_path)
        calibrated_path = vocabulary.get("model_calibrated_path") or vocabulary.get("calibrated_model")
        if calibrated_path:
            candidate = Path(calibrated_path)
            if not candidate.is_absolute():
                candidate = self.vocabulary_path.parent / candidate
            self.calibrated_module = _jit_load(candidate) if candidate.exists() else None
        else:
            self.calibrated_module = None
        self.device = torch.device("cpu")

    @classmethod
    def from_bundle(cls, models_dir: str | Path) -> "RawTorchScorer":
        models = Path(models_dir)
        return cls(
            model_path=models / "model.pt",
            vocabulary_path=models / VOCABULARY_FILE,
            policy_path=models / POLICY_FILE,
            manifest_path=models / MANIFEST_FILE,
        )

    def _tensors(self, records) -> tuple[torch.Tensor, torch.Tensor]:
        return encode_raw_records(
            records,
            numeric_cols=self.vocabulary["numeric_cols"],
            categorical_cols=self.vocabulary["categorical_cols"],
            vocabularies=self.vocabulary["vocabularies"],
            normalization=self.vocabulary["normalization"],
            imputer_medians=self.vocabulary.get("imputer_medians"),
        )

    def predict_raw(self, records) -> np.ndarray:
        numeric, categorical = self._tensors(records)
        with torch.no_grad():
            try:
                output = self.module(numeric, categorical)
            except RuntimeError as exc:
                raise ExportError(f"Torch scorer refused input: {exc}") from exc
        values = output.cpu().numpy().astype(np.float64)
        require_finite(values, "Torch raw probability")
        return values

    def predict_calibrated(self, records) -> np.ndarray:
        numeric, categorical = self._tensors(records)
        if self.calibrated_module is not None:
            with torch.no_grad():
                try:
                    output = self.calibrated_module(numeric, categorical)
                except RuntimeError as exc:
                    raise ExportError(f"Torch calibrated scorer refused input: {exc}") from exc
            values = output.cpu().numpy().astype(np.float64)
        else:
            raw = self.predict_raw(records)
            platt = (self.policy.get("calibration") or {}).get("platt")
            if platt is None:
                values = raw
            else:
                clipped = np.clip(
                    raw, decision_policy.CALIBRATION_CLIP_LOW, decision_policy.CALIBRATION_CLIP_HIGH
                )
                values = 1.0 / (
                    1.0 + np.exp(-(float(platt["a"]) * np.log(clipped / (1.0 - clipped)) + float(platt["b"])))
                )
        require_finite(values, "Torch calibrated probability")
        return values

    def decide(self, raw_probability: Iterable[float]) -> np.ndarray:
        return decision_policy.apply_policy(raw_probability, float(self.policy["threshold_raw"]))

    def predict(self, records) -> list[dict[str, Any]]:
        raw = self.predict_raw(records)
        calibrated = self.predict_calibrated(records)
        decisions = self.decide(raw)
        return [
            {
                "probability_raw": float(raw[index]),
                "probability_calibrated": float(calibrated[index]),
                "prediction_official": int(decisions[index]),
            }
            for index in range(len(raw))
        ]


# ---------------------------------------------------------------------------
# Export orchestration helpers
# ---------------------------------------------------------------------------


def _validate_team_sql(statement: str) -> float:
    """Confirm the merged Task-2 SQL matches the formulas re-implemented in torch."""
    import re

    from .features import ENGINEERED_COLS

    for alias in ENGINEERED_COLS:
        if f"AS {alias}" not in statement:
            raise ExportError(f"team SQL is missing engineered feature {alias!r}")
    for fragment in (
        "LoanAmount / Income",
        "POW(1 + InterestRate / 1200.0, -LoanTerm)",
        "MonthsEmployed / (Age * 12.0)",
        "DTIRatio * Income",
        "Income <",
    ):
        if fragment not in statement:
            raise ExportError(
                f"team SQL changed and is not supported by the Torch export: missing {fragment!r}"
            )
    match = re.search(r"Income < ([0-9eE.+\-]+)", statement)
    if not match:
        raise ExportError("cannot find the low-income threshold in the team SQL statement")
    return float(match.group(1))


def _validation_fixture(spark, cfg: AppConfig):
    """Bounded raw-input fixture from Validation only (never the sealed Test split)."""
    path = cfg.paths.processed_dir / "splits" / EXPORT_FIXTURE_SPLIT
    if not path.exists():
        raise ExportError(f"{path} not found; run the split stage first")
    frame = spark.read.parquet(str(path))
    if cfg.data.id_col in frame.columns:
        frame = frame.orderBy(cfg.data.id_col)
    return frame.limit(EXPORT_PARITY_SAMPLE)


def _fixture_fingerprint(ids: list[str], raw_columns: list[str], rows: int) -> str:
    return sha256_json({"split": EXPORT_FIXTURE_SPLIT, "rows": rows, "columns": raw_columns, "ids": ids})


def _make_scorer(
    *,
    ohe_matrix: torch.Tensor,
    ohe_offsets: list[int],
    ohe_dims: list[int],
    numeric_mean: torch.Tensor,
    numeric_std: torch.Tensor,
    use_scaler: bool,
    linear_weights: torch.Tensor,
    linear_intercept: float,
    apply_platt: bool = False,
    platt_scale: float = 1.0,
    platt_bias: float = 0.0,
    team_kwargs: dict[str, Any] | None = None,
) -> LoanDefaultScorer:
    return LoanDefaultScorer(
        ohe_matrix=ohe_matrix,
        ohe_offsets=ohe_offsets,
        ohe_dims=ohe_dims,
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        use_scaler=use_scaler,
        is_linear=True,
        linear_weights=linear_weights,
        linear_intercept=linear_intercept,
        tree_feature=torch.zeros((1, 1), dtype=torch.long),
        tree_threshold=torch.zeros((1, 1)),
        tree_left=torch.zeros((1, 1), dtype=torch.long),
        tree_right=torch.zeros((1, 1), dtype=torch.long),
        tree_value=torch.zeros((1, 1)),
        tree_root=torch.zeros((1, 1), dtype=torch.long),
        sum_trees=False,
        apply_sigmoid=True,
        max_depth=1,
        tree_init=0.0,
        prob_scale=1.0,
        prob_bias=0.0,
        apply_platt=apply_platt,
        platt_scale=platt_scale,
        platt_bias=platt_bias,
        **(team_kwargs or {}),
    )


def _run_device_parity(scripted, numeric: torch.Tensor, categorical: torch.Tensor, reference: np.ndarray, label: str):
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    report: dict[str, Any] = {"tolerance": PARITY_TOLERANCE, "devices": {}}
    for device in devices:
        module = scripted.to(device)
        with torch.no_grad():
            try:
                output = module(numeric.to(device), categorical.to(device))
            except RuntimeError as exc:
                raise ExportError(f"parity gate failed on {device}: {exc}") from exc
        delta = assert_finite_parity(reference, output.cpu().numpy(), PARITY_TOLERANCE, f"{label} {device}")
        report["devices"][device] = {"max_abs_delta": delta}
    # ScriptModule.to() mutates in place: restore CPU so the saved artifact is portable.
    scripted.to("cpu")
    return report, devices


def _adapter_spark_frame(spark, records: list[dict[str, Any]], schema):
    """Build a Spark frame from raw adapter records, matching the fixture schema types."""
    from pyspark.sql.types import ByteType, DoubleType, FloatType, IntegerType, LongType, ShortType

    def coerce(value: Any, data_type: Any) -> Any:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        if isinstance(data_type, (ByteType, ShortType, IntegerType, LongType)):
            return int(value)
        if isinstance(data_type, (FloatType, DoubleType)):
            return float(value)
        return value

    rows = [
        tuple(coerce(record.get(field.name), field.dataType) for field in schema.fields)
        for record in records
    ]
    return spark.createDataFrame(rows, schema=schema)


def _spark_transform_probability(pipeline: PipelineModel, df, label_col: str) -> np.ndarray:
    scored = pipeline.transform(df)
    pdf = (
        scored.select(
            F.col("probability"),
            *([F.col(label_col).cast("int").alias(label_col)] if label_col in scored.columns else []),
        )
        .toPandas()
    )
    probability = np.vstack(pdf["probability"].to_numpy())[:, 1].astype(np.float64)
    return probability


def export_model(cfg: AppConfig, spark) -> dict[str, Any]:
    """Export the saved champion pipeline, run the parity gate and persist bundle artifacts."""
    models_dir = cfg.paths.models_dir
    model_path = models_dir / "loan_default_pipeline"
    if not model_path.exists():
        raise ExportError(f"{model_path} not found; run the modeling stage first")
    manifest_path = models_dir / MANIFEST_FILE
    policy_path = models_dir / POLICY_FILE
    if not manifest_path.exists() or not policy_path.exists():
        raise ExportError(
            f"bundle metadata missing ({MANIFEST_FILE} / {POLICY_FILE}); run the modeling stage first"
        )
    manifest = load_manifest(manifest_path)
    policy = load_policy(policy_path)
    if manifest.get("artifact_fingerprint") != policy.get("artifact_fingerprint"):
        raise ExportError("policy.json artifact_fingerprint does not match artifact_manifest.json")
    if manifest.get("policy_sha256") != policy_body_sha256(policy):
        raise ExportError("manifest policy_sha256 does not match policy.json")
    if manifest.get("vector_col"):
        raise ExportError(
            "preassembled vector artifact mode cannot be exported to TorchScript; "
            "use the Spark PipelineModel artifact"
        )

    pipeline = PipelineModel.load(str(model_path))
    classifier = pipeline.stages[-1]
    if not isinstance(classifier, LogisticRegressionModel) or not hasattr(classifier, "coefficients"):
        raise ExportError(
            f"Torch export supports logistic regression only; got {type(classifier).__name__}. "
            "Use the Spark PipelineModel artifact for tree/ensemble champions."
        )

    preprocessing = _extract_preprocessing(pipeline)
    indexers, encoders, scaler = (
        preprocessing["indexers"],
        preprocessing["encoders"],
        preprocessing["scaler"],
    )

    fixture = _validation_fixture(spark, cfg).cache()
    try:
        sql_transformer = preprocessing["sql_transformer"]
        imputer = preprocessing["imputer"]
        team_pipeline = sql_transformer is not None
        numeric_cols = preprocessing["numeric_cols"]
        fixture_ids = (
            [str(row[0]) for row in fixture.select(cfg.data.id_col).collect()]
            if cfg.data.id_col in fixture.columns
            else [str(index) for index in range(fixture.count())]
        )

        features_metadata = (
            PipelineModel(stages=pipeline.stages[:-1]).transform(fixture.limit(1)).schema["features"].metadata
        )
        ohe_matrix, ohe_offsets, ohe_dims, vocabularies = _build_ohe_tables(
            indexers, encoders, features_metadata
        )

        raw_categorical = [column for column, _ in _indexer_vocabularies(indexers)]
        team_kwargs: dict[str, Any] = {}
        team_threshold: float | None = None
        imputer_medians_dict: dict[str, float] | None = None
        if team_pipeline:
            from .schema import NUMERIC_COLS

            team_threshold = _validate_team_sql(sql_transformer.getStatement())
            if imputer is None:
                raise ExportError("team feature pipeline has no Imputer stage")
            replacements = imputer.surrogateDF.first().asDict()
            imputer_cols = list(imputer.getInputCols())
            imputer_medians_dict = {column: float(replacements[column]) for column in imputer_cols}
            imputer_medians = torch.tensor(
                [float(replacements[column]) for column in imputer_cols], dtype=torch.float64
            )
            column_index = {name: position for position, name in enumerate(NUMERIC_COLS)}
            numeric_cols = list(NUMERIC_COLS)
            team_kwargs = {
                "apply_team_features": True,
                "team_threshold": team_threshold,
                "impute_medians": imputer_medians,
                "apply_imputation": True,
                "col_age": column_index["Age"],
                "col_income": column_index["Income"],
                "col_loan": column_index["LoanAmount"],
                "col_months": column_index["MonthsEmployed"],
                "col_rate": column_index["InterestRate"],
                "col_term": column_index["LoanTerm"],
                "col_dti": column_index["DTIRatio"],
            }
        elif imputer is not None:
            replacements = imputer.surrogateDF.first().asDict()
            imputer_cols = list(imputer.getInputCols())
            imputer_medians_dict = {column: float(replacements[column]) for column in imputer_cols}
            exclude = set(raw_categorical)
            numeric_cols = [c for c in imputer_cols if c not in exclude] or numeric_cols
            team_kwargs = {
                "impute_medians": torch.tensor(
                    [float(replacements[column]) for column in imputer_cols if column not in exclude],
                    dtype=torch.float64,
                ),
                "apply_imputation": True,
            }

        if scaler is not None:
            numeric_mean = torch.tensor(scaler.mean.toArray(), dtype=torch.float64)
            numeric_std = torch.tensor(scaler.std.toArray(), dtype=torch.float64)
            use_scaler = True
            scaler_mean_list: list[float] | None = [float(v) for v in scaler.mean.toArray()]
            scaler_std_list: list[float] | None = [float(v) for v in scaler.std.toArray()]
        else:
            numeric_mean = torch.zeros(1, dtype=torch.float64)
            numeric_std = torch.ones(1, dtype=torch.float64)
            use_scaler = False
            scaler_mean_list = None
            scaler_std_list = None

        linear_weights = torch.tensor(classifier.coefficients.toArray(), dtype=torch.float64)
        linear_intercept = float(classifier.intercept)
        if not bool(torch.isfinite(linear_weights).all()):
            raise ExportError("classifier coefficients contain non-finite values")

        # --- Spark reference predictions on the Validation fixture ---
        raw_columns = list(numeric_cols) + raw_categorical
        missing_raw = [column for column in raw_columns if column not in fixture.columns]
        if missing_raw:
            raise ExportError(f"validation fixture is missing raw columns: {missing_raw}")
        fixture_raw = fixture.select(
            *([F.col(cfg.data.id_col)] if cfg.data.id_col in fixture.columns else []),
            *[F.col(column) for column in raw_columns],
        )
        spark_probability = _spark_transform_probability(pipeline, fixture_raw, cfg.data.label_col)
        require_finite(spark_probability, "Spark fixture probability")

        fixture_pdf = fixture_raw.toPandas()
        if cfg.data.id_col in fixture_pdf.columns:
            fixture_pdf = fixture_pdf.drop(columns=[cfg.data.id_col])

        # Coded tensors from Spark preprocessing (same OHE slots as the export).
        prepared = PipelineModel(stages=pipeline.stages[:-1]).transform(fixture_raw)
        idx_cols = [f"{column}_idx" for column in raw_categorical]
        coded = prepared.select(*[F.col(c) for c in idx_cols]).toPandas()
        categorical_codes = torch.tensor(coded[idx_cols].to_numpy(dtype=np.int64), dtype=torch.long)
        numeric_values = torch.tensor(
            fixture_pdf[numeric_cols].to_numpy(dtype=np.float64), dtype=torch.float64
        )

        scorer = _make_scorer(
            ohe_matrix=ohe_matrix,
            ohe_offsets=ohe_offsets,
            ohe_dims=ohe_dims,
            numeric_mean=numeric_mean,
            numeric_std=numeric_std,
            use_scaler=use_scaler,
            linear_weights=linear_weights,
            linear_intercept=linear_intercept,
            team_kwargs=team_kwargs,
        )
        scripted = jit_script(scorer)
        parity, devices = _run_device_parity(
            scripted, numeric_values, categorical_codes, spark_probability, "probability"
        )
        parity["fixture"] = {
            "split": EXPORT_FIXTURE_SPLIT,
            "rows": int(len(spark_probability)),
            "columns": raw_columns,
            "fixture_sha256": _fixture_fingerprint(fixture_ids, raw_columns, int(len(spark_probability))),
        }

        # Raw adapter parity: dirty/null/unseen edge records plus a fixture subset.
        normalization = manifest.get("normalization") or {}
        vocabulary_map = {column: labels for column, labels in zip(raw_categorical, vocabularies)}
        allow_missing = imputer_medians_dict is not None
        sample_count = min(100, len(fixture_pdf))
        adapter_records = fixture_pdf.iloc[:sample_count].to_dict(orient="records")
        edge_records: list[dict[str, Any]] = []
        if adapter_records:
            base = dict(adapter_records[0])
            if raw_categorical:
                null_cat = dict(base)
                null_cat[raw_categorical[0]] = None
                edge_records.append(null_cat)
                unseen_cat = dict(base)
                unseen_cat[raw_categorical[0]] = "__UNSEEN_CATEGORY__"
                edge_records.append(unseen_cat)
            if allow_missing and numeric_cols:
                null_num = dict(base)
                null_num[numeric_cols[0]] = None
                edge_records.append(null_num)
        adapter_records = adapter_records + edge_records
        adapter_numeric, adapter_categorical = encode_raw_records(
            adapter_records,
            numeric_cols=numeric_cols,
            categorical_cols=raw_categorical,
            vocabularies=vocabulary_map,
            normalization=normalization,
            imputer_medians=imputer_medians_dict,
        )
        with torch.no_grad():
            adapter_torch_probability = scripted(adapter_numeric, adapter_categorical).cpu().numpy()
        # Spark reference for the same records (feature columns are re-assembled as typed columns).
        schema = fixture.select(*[F.col(column) for column in raw_columns]).schema
        adapter_spark_df = _adapter_spark_frame(spark, adapter_records, schema)
        adapter_spark_probability = _spark_transform_probability(pipeline, adapter_spark_df, cfg.data.label_col)
        adapter_delta = assert_finite_parity(
            adapter_spark_probability,
            adapter_torch_probability,
            PARITY_TOLERANCE,
            "raw-adapter probability",
        )
        parity["raw_adapter"] = {
            "rows": int(len(adapter_records)),
            "includes_null": any(
                any(value is None for value in record.values()) for record in edge_records
            ),
            "includes_unseen_category": bool(raw_categorical),
            "max_abs_delta": adapter_delta,
        }

        # Official decision parity using the centralized policy on raw probabilities.
        threshold_raw = float(policy["threshold_raw"])
        official_spark = decision_policy.apply_policy(spark_probability, threshold_raw)
        official_torch = decision_policy.apply_policy(
            scripted(numeric_values, categorical_codes).detach().cpu().numpy().astype(np.float64), threshold_raw
        )
        decision_delta = np.abs(spark_probability - threshold_raw)
        decision_mismatch = np.flatnonzero(official_spark != official_torch)
        outside_boundary = [
            int(index) for index in decision_mismatch if float(decision_delta[index]) > PARITY_TOLERANCE
        ]
        if outside_boundary:
            raise ExportError(
                f"decision parity failed on fixture rows {outside_boundary[:5]}; "
                "raw probabilities straddle threshold due to non-numerical error"
            )
        parity["decisions"] = {
            "threshold_raw": threshold_raw,
            "mismatches": int(decision_mismatch.size),
            "boundary_band_tolerance": PARITY_TOLERANCE,
            "threshold_boundary_rows": int(np.count_nonzero(decision_delta <= PARITY_TOLERANCE)),
        }

        # Optional Platt calibration module (fitted on Validation by training).
        platt = decision_policy.validate_platt(manifest.get("platt"))
        calibrated_scripted = None
        if platt is not None:
            calibrated_scorer = _make_scorer(
                ohe_matrix=ohe_matrix,
                ohe_offsets=ohe_offsets,
                ohe_dims=ohe_dims,
                numeric_mean=numeric_mean,
                numeric_std=numeric_std,
                use_scaler=use_scaler,
                linear_weights=linear_weights,
                linear_intercept=linear_intercept,
                apply_platt=True,
                platt_scale=platt["a"],
                platt_bias=platt["b"],
                team_kwargs=team_kwargs,
            )
            calibrated_scripted = jit_script(calibrated_scorer)
            clipped = np.clip(
                spark_probability,
                decision_policy.CALIBRATION_CLIP_LOW,
                decision_policy.CALIBRATION_CLIP_HIGH,
            )
            expected_calibrated = 1.0 / (
                1.0 + np.exp(-(platt["a"] * np.log(clipped / (1.0 - clipped)) + platt["b"]))
            )
            calibrated_parity, _ = _run_device_parity(
                calibrated_scripted,
                numeric_values,
                categorical_codes,
                expected_calibrated,
                "calibrated probability",
            )
            parity["platt"] = {"a": platt["a"], "b": platt["b"], "devices": calibrated_parity["devices"]}
            parity["platt"]["threshold_calibrated"] = float(policy["threshold_calibrated"])

        if not team_pipeline:
            preprocessing_only = PipelineModel(stages=pipeline.stages[:-1])
            assembled_pdf = (
                preprocessing_only.transform(fixture_raw)
                .select(vector_to_array(F.col("features")).alias("feature_array"))
                .toPandas()
            )
            spark_features = np.vstack(assembled_pdf["feature_array"].to_numpy())
            with torch.no_grad():
                blocks = [numeric_values]
                for index in range(len(ohe_dims)):
                    row = categorical_codes[:, index] + ohe_offsets[index]
                    blocks.append(ohe_matrix.index_select(0, row).narrow(1, 0, ohe_dims[index]))
                torch_features = torch.cat(blocks, 1).numpy()
            if use_scaler:
                torch_features[:, : numeric_mean.numel()] = (
                    torch_features[:, : numeric_mean.numel()] - numeric_mean.numpy()
                ) / numeric_std.numpy()
            feature_delta = assert_finite_parity(
                spark_features, torch_features, 1e-5, "preprocessing features"
            )
            parity["feature_parity"] = {
                "max_abs_delta": feature_delta,
                "max_rel_delta": feature_delta,
                "rows": int(spark_features.shape[0]),
            }
        else:
            parity["feature_parity"] = {
                "note": "team SQL features are built inside the module; raw-adapter probability parity is the gate"
            }

        # --- save modules (CPU) and verify reload on CPU ---
        model_file = models_dir / "model.pt"
        tmp_model = models_dir / "model.pt.tmp"
        scripted.save(str(tmp_model))
        tmp_model.replace(model_file)
        reloaded = _jit_load(model_file)
        reload_parity: dict[str, Any] = {"devices": {}, "tolerance": PARITY_TOLERANCE}
        with torch.no_grad():
            reloaded_output = reloaded(numeric_values, categorical_codes).cpu().numpy()
        reload_delta = assert_finite_parity(spark_probability, reloaded_output, PARITY_TOLERANCE, "reloaded CPU model")
        reload_parity["devices"]["cpu"] = {"max_abs_delta": reload_delta}
        parity["reload_cpu"] = reload_parity

        calibrated_file: Path | None = None
        if calibrated_scripted is not None:
            calibrated_file = models_dir / "model_calibrated.pt"
            tmp_calibrated = models_dir / "model_calibrated.pt.tmp"
            calibrated_scripted.save(str(tmp_calibrated))
            tmp_calibrated.replace(calibrated_file)
            reloaded_cal = _jit_load(calibrated_file)
            with torch.no_grad():
                reloaded_cal_output = reloaded_cal(numeric_values, categorical_codes).cpu().numpy()
            assert_finite_parity(
                expected_calibrated, reloaded_cal_output, PARITY_TOLERANCE, "reloaded CPU calibrated model"
            )

        # --- vocabulary schema v2 + manifest update + policy consistency ---
        exported_at = datetime.now(timezone.utc).isoformat()
        export_manifest = dict(manifest)
        export_manifest.update(
            {
                "export": {
                    "mode": "torch_cpu",
                    "model_pt": model_file.name,
                    "model_calibrated_pt": calibrated_file.name if calibrated_file is not None else None,
                    "vocabulary": VOCABULARY_FILE,
                    "classifier": type(classifier).__name__,
                    "exported_at": exported_at,
                    "fixture_split": EXPORT_FIXTURE_SPLIT,
                    "fixture_rows": int(len(spark_probability)),
                },
                "vocabularies": vocabulary_map,
                "normalization": normalization,
                "unknown_category_policy": manifest.get("unknown_category_policy")
                or "len(vocabulary) for every categorical column (Spark handleInvalid=keep)",
                "imputer_medians": imputer_medians_dict,
                "scaler_mean": scaler_mean_list,
                "scaler_std": scaler_std_list,
                "threshold_raw": threshold_raw,
                "threshold_calibrated": float(policy["threshold_calibrated"]),
                "platt": platt,
                "policy_name": policy["policy_name"],
                "policy_version": policy["policy_version"],
                "policy_sha256": policy_body_sha256(policy),
                "low_income_threshold": team_threshold
                if team_kwargs.get("apply_team_features")
                else manifest.get("low_income_threshold"),
                "supported_modes": ["spark_pipeline", "torch_cpu"],
                "unsupported_modes": list(UNSUPPORTED_MODES),
                "parity": parity,
            }
        )
        manifest = update_manifest(manifest_path, export_manifest)
        if manifest["artifact_fingerprint"] != policy.get("artifact_fingerprint"):
            # Export-only fields are excluded from the fingerprint; reaching here means
            # a core field changed and the policy artifact must be re-checked.
            raise ExportError("artifact_fingerprint changed during export; policy bundle is inconsistent")

        vocabulary_payload = {
            "schema_version": SCHEMA_VERSION,
            "created_at": exported_at,
            "export_mode": "torch_cpu",
            "model_version": manifest["model_version"],
            "artifact_fingerprint": manifest["artifact_fingerprint"],
            "numeric_cols": list(numeric_cols),
            "categorical_cols": raw_categorical,
            "vocabularies": vocabulary_map,
            "normalization": normalization,
            "unknown_category_policy": manifest["unknown_category_policy"],
            "unknown_codes": {column: len(vocabulary_map[column]) for column in raw_categorical},
            "imputer_medians": imputer_medians_dict,
            "scaler_mean": scaler_mean_list,
            "scaler_std": scaler_std_list,
            "classifier": type(classifier).__name__,
            "feature_source": "team_pipeline" if team_pipeline else manifest.get("feature_source", "raw"),
            "low_income_threshold": manifest.get("low_income_threshold"),
            "threshold_raw": threshold_raw,
            "threshold_calibrated": float(policy["threshold_calibrated"]),
            "platt": platt,
            "policy": policy,
            "label_col": cfg.data.label_col,
            "id_col": cfg.data.id_col,
            "model_pt": model_file.name,
            "calibrated_model": calibrated_file.name if calibrated_file is not None else None,
            "supported_modes": ["spark_pipeline", "torch_cpu"],
            "unsupported_modes": list(UNSUPPORTED_MODES),
            "exported_at": exported_at,
        }
        validate_vocabulary(vocabulary_payload)
        vocabulary_file = models_dir / VOCABULARY_FILE
        write_json(vocabulary_file, vocabulary_payload)

        parity_report = {
            "model": str(model_file),
            "calibrated_model": str(calibrated_file) if calibrated_file is not None else None,
            "vocabulary": str(vocabulary_file),
            "classifier": type(classifier).__name__,
            "exported_at": exported_at,
            "fixture_split": EXPORT_FIXTURE_SPLIT,
            "n_samples": int(len(spark_probability)),
            "parity": parity,
            "policy": {
                "policy_version": policy["policy_version"],
                "threshold_raw": threshold_raw,
                "threshold_calibrated": float(policy["threshold_calibrated"]),
            },
            "artifact_fingerprint": manifest["artifact_fingerprint"],
        }
        write_json(cfg.paths.metrics_dir / "export_parity.json", parity_report)
        return {
            "model_pt": str(model_file),
            "model_calibrated_pt": str(calibrated_file) if calibrated_file is not None else None,
            "vocabulary": str(vocabulary_file),
            "manifest": str(manifest_path),
            "policy": str(policy_path),
            "classifier": type(classifier).__name__,
            "max_abs_delta": parity["devices"]["cpu"]["max_abs_delta"],
            "calibrated": calibrated_file is not None,
            "devices": devices,
            "fixture_split": EXPORT_FIXTURE_SPLIT,
            "supported_modes": ["spark_pipeline", "torch_cpu"],
            "unsupported_modes": list(UNSUPPORTED_MODES),
        }
    finally:
        fixture.unpersist()
