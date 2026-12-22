"""Model zoo and Spark ML pipeline builders.

Four MLlib classifiers are compared (Logistic Regression, Decision Tree,
Random Forest, Gradient-Boosted Trees). Each spec carries a coarse base grid
(for the comparison round) and a focused extended grid (for the top models).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    Classifier,
    DecisionTreeClassifier,
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.tuning import ParamGridBuilder


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    factory: Callable[[], Classifier]
    base_grid: dict[str, list[Any]]
    extended_grid: dict[str, list[Any]]
    needs_scaling: bool = False


def model_zoo(seed: int) -> dict[str, ModelSpec]:
    return {
        "lr": ModelSpec(
            name="lr",
            display_name="Logistic Regression",
            factory=lambda: LogisticRegression(maxIter=200),
            base_grid={"regParam": [0.0, 0.01, 0.1], "elasticNetParam": [0.0, 0.5]},
            extended_grid={"regParam": [0.001, 0.01, 0.05], "elasticNetParam": [0.0]},
            needs_scaling=True,
        ),
        "dt": ModelSpec(
            name="dt",
            display_name="Decision Tree",
            factory=lambda: DecisionTreeClassifier(seed=seed),
            base_grid={"maxDepth": [5, 8, 12], "minInstancesPerNode": [10, 50]},
            extended_grid={"maxDepth": [8, 12, 16], "minInstancesPerNode": [5, 10]},
        ),
        "rf": ModelSpec(
            name="rf",
            display_name="Random Forest",
            factory=lambda: RandomForestClassifier(seed=seed),
            base_grid={"numTrees": [100, 300], "maxDepth": [6, 10]},
            extended_grid={"numTrees": [200, 400], "maxDepth": [8, 12]},
        ),
        "gbt": ModelSpec(
            name="gbt",
            display_name="Gradient-Boosted Trees",
            factory=lambda: GBTClassifier(seed=seed),
            base_grid={"maxIter": [50, 100], "maxDepth": [4, 6]},
            extended_grid={"maxIter": [100, 150], "maxDepth": [6, 8], "stepSize": [0.1]},
        ),
    }


def build_preprocessing(
    numeric_cols: tuple[str, ...],
    categorical_cols: tuple[str, ...],
    needs_scaling: bool,
) -> list:
    """StringIndexer -> OneHotEncoder -> (optional scaling) -> VectorAssembler."""
    indexers = [
        StringIndexer(inputCol=column, outputCol=f"{column}_idx", handleInvalid="keep")
        for column in categorical_cols
    ]
    encoders = [
        OneHotEncoder(inputCol=f"{column}_idx", outputCol=f"{column}_ohe", dropLast=True, handleInvalid="keep")
        for column in categorical_cols
    ]
    ohe_cols = [f"{column}_ohe" for column in categorical_cols]
    stages: list = indexers + encoders
    if needs_scaling:
        stages += [
            VectorAssembler(inputCols=list(numeric_cols), outputCol="_numeric_vec"),
            StandardScaler(inputCol="_numeric_vec", outputCol="_numeric_scaled", withMean=True, withStd=True),
            VectorAssembler(inputCols=["_numeric_scaled"] + ohe_cols, outputCol="features"),
        ]
    else:
        stages.append(VectorAssembler(inputCols=list(numeric_cols) + ohe_cols, outputCol="features"))
    return stages


def build_pipeline(
    spec: ModelSpec,
    numeric_cols: tuple[str, ...],
    categorical_cols: tuple[str, ...],
    label_col: str,
    weight_col: str | None = None,
    vector_col: str | None = None,
    external_stages: list | None = None,
) -> Pipeline:
    """Full pipeline for one model.

    ``external_stages`` lets the merged Task-2 feature/preprocessing stages run
    inside the fitted pipeline (their last stage outputs ``features``).
    """
    classifier = spec.factory()
    classifier.setLabelCol(label_col)
    classifier.setFeaturesCol(vector_col or "features")
    if weight_col:
        classifier.setWeightCol(weight_col)
    if external_stages is not None:
        stages = list(external_stages)
    elif vector_col:
        stages = []
    else:
        stages = build_preprocessing(numeric_cols, categorical_cols, spec.needs_scaling)
    return Pipeline(stages=stages + [classifier])


def build_param_grid(pipeline: Pipeline, grid: dict[str, list[Any]]) -> list[dict]:
    """Translate a {paramName: values} dict into MLlib param maps."""
    classifier = pipeline.getStages()[-1]
    builder = ParamGridBuilder()
    for name, values in grid.items():
        builder = builder.addGrid(classifier.getParam(name), values)
    return builder.build()


def grid_size(grid: dict[str, list[Any]]) -> int:
    size = 1
    for values in grid.values():
        size *= len(values)
    return size


def set_classifier_params(pipeline: Pipeline, params: dict[str, Any]) -> Pipeline:
    """Apply a param-name -> value mapping to the pipeline's classifier."""
    classifier = pipeline.getStages()[-1]
    for name, value in params.items():
        classifier.set(classifier.getParam(name), value)
    return pipeline
