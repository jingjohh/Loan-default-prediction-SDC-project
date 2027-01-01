"""Export the champion Spark pipeline to TorchScript (``model.pt``).

The exported module contains the *whole* scoring path: categorical encoding
(index -> one-hot, drop-last), numeric scaling (for linear models), feature
assembly and the classifier itself (linear coefficients or vectorized tree
traversal). The JVM is only used to read the trained parameters.

A numerical parity gate compares TorchScript probabilities against Spark on
the sealed test split; the export fails if max |delta| exceeds 1e-6.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import numpy as np
import torch

try:  # some torch builds (e.g. 2.16 CPU here) do not re-export script from torch.jit
    from torch.jit import script as jit_script
except ImportError:  # pragma: no cover - compatibility path
    from torch.jit._script import script as jit_script
from pyspark.ml import PipelineModel
from pyspark.ml.classification import (
    DecisionTreeClassificationModel,
    GBTClassificationModel,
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

from .config import AppConfig

PARITY_TOLERANCE = 1e-6


class ExportError(RuntimeError):
    """Raised when the champion pipeline cannot be exported faithfully."""


# ---------------------------------------------------------------------------
# TorchScript scoring module
# ---------------------------------------------------------------------------


class LoanDefaultScorer(torch.nn.Module):
    """Preprocessing + champion classifier in a single TorchScript module."""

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
            # Classification trees keep the class distribution here; node.prediction()
            # is only the majority label.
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
        # Sentinels: self-looping leaves with zero contribution.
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
        "max_depth": max_depth + 1,  # one extra step to settle on leaves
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
        raise ExportError("no VectorAssembler producing 'features' found in the pipeline")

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
        if indexer.getInputCols() is not None:
            pairs.extend((column, list(labels)) for column, labels in zip(indexer.getInputCols(), indexer.labelsArray))
        else:
            pairs.append((indexer.getInputCol(), list(indexer.labels)))
    return pairs


def _encoder_outputs(encoders: list[OneHotEncoderModel]) -> list[str]:
    outputs: list[str] = []
    for encoder in encoders:
        if encoder.getOutputCols() is not None:
            outputs.extend(encoder.getOutputCols())
        else:
            outputs.append(encoder.getOutputCol())
    return outputs


def _build_ohe_tables(
    indexers: list[StringIndexerModel],
    encoders: list[OneHotEncoderModel],
    features_metadata: dict,
) -> tuple[torch.Tensor, list[int], list[int], list[list[str]]]:
    """Reconstruct each one-hot block from the assembler's output metadata.

    The metadata lists the actual output slots (one per kept category plus the
    'unknown' bucket), in slot order, so it is the ground truth for both the
    block width and the code -> slot mapping. A category dropped by ``dropLast``
    has no slot and encodes to all zeros.
    """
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
        # The lookup table has one row per possible code (0..k), so offsets must
        # follow the row layout, not the one-hot width.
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
# Export orchestration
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


def export_model(cfg: AppConfig, spark) -> dict[str, Any]:
    """Export the saved champion pipeline, run the parity gate and persist model.pt."""
    model_path = cfg.paths.models_dir / "loan_default_pipeline"
    if not model_path.exists():
        raise ExportError(f"{model_path} not found; run the modeling stage first")
    pipeline = PipelineModel.load(str(model_path))
    classifier = pipeline.stages[-1]

    preprocessing = _extract_preprocessing(pipeline)
    indexers, encoders, scaler = (
        preprocessing["indexers"],
        preprocessing["encoders"],
        preprocessing["scaler"],
    )

    # Reference data and the assembler's feature metadata (exact OHE layout).
    test_df = spark.read.parquet(str(cfg.paths.processed_dir / "splits" / "test"))
    preprocessing_model = PipelineModel(stages=pipeline.stages[:-1])
    features_metadata = preprocessing_model.transform(test_df.limit(1)).schema["features"].metadata
    ohe_matrix, ohe_offsets, ohe_dims, vocabularies = _build_ohe_tables(indexers, encoders, features_metadata)

    numeric_cols = preprocessing["numeric_cols"]
    sql_transformer = preprocessing["sql_transformer"]
    imputer = preprocessing["imputer"]
    team_pipeline = sql_transformer is not None
    team_kwargs: dict[str, Any] = {}
    if team_pipeline:
        from .schema import NUMERIC_COLS

        team_threshold = _validate_team_sql(sql_transformer.getStatement())
        if imputer is None:
            raise ExportError("team feature pipeline has no Imputer stage")
        replacements = imputer.surrogateDF.first().asDict()
        impute_medians = torch.tensor(
            [float(replacements[column]) for column in imputer.getInputCols()], dtype=torch.float64
        )
        column_index = {name: position for position, name in enumerate(NUMERIC_COLS)}
        numeric_cols = list(NUMERIC_COLS)
        team_kwargs = {
            "apply_team_features": True,
            "team_threshold": team_threshold,
            "impute_medians": impute_medians,
            "apply_imputation": True,
            "col_age": column_index["Age"],
            "col_income": column_index["Income"],
            "col_loan": column_index["LoanAmount"],
            "col_months": column_index["MonthsEmployed"],
            "col_rate": column_index["InterestRate"],
            "col_term": column_index["LoanTerm"],
            "col_dti": column_index["DTIRatio"],
        }
    if scaler is not None:
        numeric_mean = torch.tensor(scaler.mean.toArray(), dtype=torch.float64)
        numeric_std = torch.tensor(scaler.std.toArray(), dtype=torch.float64)
        use_scaler = True
    else:
        numeric_mean = torch.zeros(1, dtype=torch.float64)
        numeric_std = torch.ones(1, dtype=torch.float64)
        use_scaler = False

    # --- classifier parameters ---
    is_linear = hasattr(classifier, "coefficients")
    tree_payload = {
        "feature": torch.zeros((1, 1), dtype=torch.long),
        "threshold": torch.zeros((1, 1)),
        "left": torch.zeros((1, 1), dtype=torch.long),
        "right": torch.zeros((1, 1), dtype=torch.long),
        "value": torch.zeros((1, 1)),
        "root": torch.zeros((1, 1), dtype=torch.long),
        "max_depth": 1,
        "n_trees": 1,
    }
    if is_linear:
        linear_weights = torch.tensor(classifier.coefficients.toArray(), dtype=torch.float64)
        linear_intercept = float(classifier.intercept)
        sum_trees = False
    else:
        linear_weights = torch.zeros(1, dtype=torch.float64)
        linear_intercept = 0.0
        if isinstance(classifier, (GBTClassificationModel, RandomForestClassificationModel)):
            java_trees = _java_list(classifier._java_obj.trees())
        elif isinstance(classifier, DecisionTreeClassificationModel):
            java_trees = [classifier._java_obj]
        else:
            raise ExportError(f"unsupported classifier for tree export: {type(classifier).__name__}")
        tree_weights = None
        if isinstance(classifier, GBTClassificationModel):
            tree_weights = [float(weight) for weight in _java_list(classifier._java_obj.treeWeights())]
        tree_payload = _tree_tensors(
            java_trees,
            tree_weights,
            use_impurity_stats=not isinstance(classifier, GBTClassificationModel),
        )
        sum_trees = isinstance(classifier, GBTClassificationModel)

    # --- reference predictions from Spark on the test split ---
    prepared = preprocessing_model.transform(test_df)
    idx_cols = [f"{column}_idx" for column, _ in _indexer_vocabularies(indexers)]
    numeric_df = prepared.select(
        cfg.data.id_col,
        cfg.data.label_col,
        *[F.col(c) for c in numeric_cols],
        *[F.col(c) for c in idx_cols],
        vector_to_array(F.col("features")).alias("feature_array"),
    )
    predictions = classifier.transform(prepared).select(
        cfg.data.id_col,
        F.col("rawPrediction").alias("rawPrediction"),
        F.col("probability").alias("probability"),
    )
    merged = numeric_df.join(predictions, on=cfg.data.id_col).toPandas()

    categorical_codes = torch.tensor(merged[idx_cols].to_numpy(dtype=np.int64), dtype=torch.long)
    numeric_values = torch.tensor(merged[numeric_cols].to_numpy(dtype=np.float64), dtype=torch.float64)
    raw_matrix = np.vstack(merged["rawPrediction"].to_numpy())
    spark_raw0, spark_raw1 = raw_matrix[:, 0], raw_matrix[:, 1]
    spark_probability = np.vstack(merged["probability"].to_numpy())[:, 1]
    spark_features = np.vstack(merged["feature_array"].to_numpy())

    # --- determine the tree post-processing mapping ---
    tree_init, prob_scale, prob_bias, apply_sigmoid = 0.0, 1.0, 0.0, True
    if not is_linear:
        scorer = LoanDefaultScorer(
            ohe_matrix=ohe_matrix,
            ohe_offsets=ohe_offsets,
            ohe_dims=ohe_dims,
            numeric_mean=numeric_mean,
            numeric_std=numeric_std,
            use_scaler=use_scaler,
            is_linear=False,
            linear_weights=linear_weights,
            linear_intercept=linear_intercept,
            tree_feature=tree_payload["feature"],
            tree_threshold=tree_payload["threshold"],
            tree_left=tree_payload["left"],
            tree_right=tree_payload["right"],
            tree_value=tree_payload["value"],
            tree_root=tree_payload["root"],
            sum_trees=sum_trees,
            apply_sigmoid=False,
            max_depth=tree_payload["max_depth"],
            tree_init=0.0,
            prob_scale=1.0,
            prob_bias=0.0,
            **team_kwargs,
        )
        with torch.no_grad():
            tree_score = scorer(numeric_values, categorical_codes).numpy()
        if sum_trees:
            # MLlib binary margin: probability = sigmoid(raw[1] - raw[0]).
            margin = spark_raw1 - spark_raw0
            design = np.vstack([tree_score, np.ones_like(tree_score)]).T
            (slope, offset), *_ = np.linalg.lstsq(design, margin, rcond=None)
            residual = float(np.max(np.abs(slope * tree_score + offset - margin)))
            if residual > 1e-5:
                raise ExportError(f"tree sum does not reproduce the Spark margin (max residual {residual:.3e})")
            if float(np.max(np.abs(1 / (1 + np.exp(-margin)) - spark_probability))) > 1e-6:
                raise ExportError("sigmoid(margin) does not reproduce Spark probability")
            snapped = float(round(slope)) if abs(slope - round(slope)) < 1e-3 else float(slope)
            prob_scale, prob_bias, apply_sigmoid = snapped, float(offset), True
        else:
            delta = float(np.max(np.abs(tree_score - spark_probability)))
            if delta > 1e-6:
                worst = int(np.argmax(np.abs(tree_score - spark_probability)))
                raise ExportError(
                    "mean-of-trees does not reproduce Spark probability "
                    f"(max delta {delta:.3e} at row {worst}: torch={tree_score[worst]:.6f}, spark={spark_probability[worst]:.6f})"
                )
            apply_sigmoid = False  # leaf values already are probabilities

    # --- final module + parity gate ---
    def make_scorer(apply_platt: bool = False, platt_scale: float = 1.0, platt_bias: float = 0.0) -> LoanDefaultScorer:
        return LoanDefaultScorer(
            ohe_matrix=ohe_matrix,
            ohe_offsets=ohe_offsets,
            ohe_dims=ohe_dims,
            numeric_mean=numeric_mean,
            numeric_std=numeric_std,
            use_scaler=use_scaler,
            is_linear=is_linear,
            linear_weights=linear_weights,
            linear_intercept=linear_intercept,
            tree_feature=tree_payload["feature"],
            tree_threshold=tree_payload["threshold"],
            tree_left=tree_payload["left"],
            tree_right=tree_payload["right"],
            tree_value=tree_payload["value"],
            tree_root=tree_payload["root"],
            sum_trees=sum_trees,
            apply_sigmoid=apply_sigmoid,
            max_depth=tree_payload["max_depth"],
            tree_init=tree_init,
            prob_scale=prob_scale,
            prob_bias=prob_bias,
            apply_platt=apply_platt,
            platt_scale=platt_scale,
            platt_bias=platt_bias,
            **team_kwargs,
        )

    scripted = jit_script(make_scorer())

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    parity: dict[str, Any] = {"tolerance": PARITY_TOLERANCE, "devices": {}}
    for device in devices:
        module = scripted.to(device)
        with torch.no_grad():
            torch_probability = module(numeric_values.to(device), categorical_codes.to(device)).cpu().numpy()
        max_delta = float(np.max(np.abs(torch_probability - spark_probability)))
        parity["devices"][device] = {"max_abs_delta": max_delta}
        if max_delta > PARITY_TOLERANCE:
            raise ExportError(f"parity gate failed on {device}: max |delta| = {max_delta:.3e} > {PARITY_TOLERANCE}")
    # ScriptModule.to() mutates in place: restore CPU so the saved artifact is portable.
    scripted.to("cpu")

    # --- optional Platt calibration (fitted on validation) ---
    platt: dict[str, float] | None = None
    platt_path = cfg.paths.metrics_dir / "platt_calibration.json"
    calibrated_scripted = None
    if platt_path.exists():
        platt_payload = json.loads(platt_path.read_text(encoding="utf-8"))
        platt = {"a": float(platt_payload["a"]), "b": float(platt_payload["b"])}
        calibrated_scripted = jit_script(make_scorer(True, platt["a"], platt["b"]))
        clipped = np.clip(spark_probability, 1e-7, 1 - 1e-7)
        expected_calibrated = 1 / (1 + np.exp(-(platt["a"] * np.log(clipped / (1 - clipped)) + platt["b"])))
        parity["platt"] = {"a": platt["a"], "b": platt["b"], "devices": {}}
        for device in devices:
            module = calibrated_scripted.to(device)
            with torch.no_grad():
                torch_calibrated = module(numeric_values.to(device), categorical_codes.to(device)).cpu().numpy()
            delta = float(np.max(np.abs(torch_calibrated - expected_calibrated)))
            parity["platt"]["devices"][device] = {"max_abs_delta": delta}
            if delta > PARITY_TOLERANCE:
                raise ExportError(f"calibration parity failed on {device}: max |delta| = {delta:.3e}")
        calibrated_scripted.to("cpu")

    if team_pipeline:
        parity["feature_parity"] = "skipped: features are built inside the exported module; probability parity is the gate"
    else:
        # Explicit preprocessing parity for diagnostics.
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
        absolute_delta = float(np.max(np.abs(torch_features - spark_features)))
        scale = np.maximum(np.abs(spark_features), 1.0)
        feature_delta = float(np.max(np.abs(torch_features - spark_features) / scale))
        parity["max_feature_delta_abs"] = absolute_delta
        parity["max_feature_delta_rel"] = feature_delta
        if feature_delta > 1e-5:
            raise ExportError(f"preprocessing parity failed: max relative |delta| = {feature_delta:.3e}")

    model_file = cfg.paths.models_dir / "model.pt"
    (calibrated_scripted if calibrated_scripted is not None else scripted).save(str(model_file))
    threshold_raw = (
        json.loads((cfg.paths.metrics_dir / "thresholds.json").read_text(encoding="utf-8"))["primary_threshold"]
        if (cfg.paths.metrics_dir / "thresholds.json").exists()
        else None
    )
    threshold_calibrated = None
    if threshold_raw is not None and platt is not None:
        clipped = min(max(float(threshold_raw), 1e-7), 1 - 1e-7)
        threshold_calibrated = float(
            1 / (1 + np.exp(-(platt["a"] * np.log(clipped / (1 - clipped)) + platt["b"])))
        )
    vocabulary = {
        "numeric_cols": numeric_cols,
        "categorical_cols": [column for column, _ in _indexer_vocabularies(indexers)],
        "vocabularies": {
            column: labels
            for (column, _), labels in zip(_indexer_vocabularies(indexers), vocabularies)
        },
        "unknown_code": "len(vocabulary) for every categorical column",
        "label_col": cfg.data.label_col,
        "id_col": cfg.data.id_col,
        "classifier": type(classifier).__name__,
        "feature_source": "team_pipeline" if team_pipeline else "raw_preprocessing",
        "low_income_threshold": team_kwargs.get("team_threshold"),
        "threshold_raw": threshold_raw,
        "threshold_calibrated": threshold_calibrated,
        "platt": platt,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    (cfg.paths.models_dir / "model_vocabulary.json").write_text(json.dumps(vocabulary, indent=2), encoding="utf-8")

    parity_report = {
        "model": str(model_file),
        "classifier": type(classifier).__name__,
        "n_trees": tree_payload["n_trees"],
        "max_depth": tree_payload["max_depth"],
        "tree_init": tree_init,
        "prob_scale": prob_scale,
        "prob_bias": prob_bias,
        "parity": parity,
        "n_samples": int(len(merged)),
    }
    (cfg.paths.metrics_dir / "export_parity.json").write_text(json.dumps(parity_report, indent=2), encoding="utf-8")
    return {
        "model_pt": str(model_file),
        "vocabulary": str(cfg.paths.models_dir / "model_vocabulary.json"),
        "classifier": type(classifier).__name__,
        "max_abs_delta": parity["devices"]["cpu"]["max_abs_delta"],
        "calibrated": calibrated_scripted is not None,
        "devices": list(parity["devices"]),
    }
