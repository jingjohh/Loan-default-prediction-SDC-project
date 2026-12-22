"""Tests for the model zoo / pipeline builders (no Spark session required)."""

from __future__ import annotations

import pytest
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)

from src.models import build_param_grid, build_pipeline, grid_size, model_zoo, set_classifier_params

NUMERIC = ("Age", "Income", "DTIRatio")
CATEGORICAL = ("Education", "EmploymentType")

# MLlib param setters create JVM objects, so these tests need an active SparkContext.
pytestmark = pytest.mark.usefixtures("spark")


@pytest.fixture
def zoo():
    return model_zoo(seed=42)


def test_zoo_has_the_four_models(zoo):
    assert set(zoo) == {"lr", "dt", "rf", "gbt"}
    for spec in zoo.values():
        assert spec.base_grid and spec.extended_grid
        assert grid_size(spec.base_grid) >= 4


@pytest.mark.parametrize(
    "key,expected",
    [("lr", LogisticRegression), ("dt", DecisionTreeClassifier), ("rf", RandomForestClassifier), ("gbt", GBTClassifier)],
)
def test_pipeline_ends_with_the_expected_classifier(zoo, key, expected):
    pipeline = build_pipeline(zoo[key], NUMERIC, CATEGORICAL, "Default", weight_col="class_weight")
    classifier = pipeline.getStages()[-1]
    assert isinstance(classifier, expected)
    assert classifier.getLabelCol() == "Default"
    assert classifier.getFeaturesCol() == "features"
    assert classifier.getWeightCol() == "class_weight"


def test_lr_pipeline_scales_numeric_features(zoo):
    stages = build_pipeline(zoo["lr"], NUMERIC, CATEGORICAL, "Default").getStages()
    assert any(type(stage).__name__ == "StandardScaler" for stage in stages)
    tree_stages = build_pipeline(zoo["rf"], NUMERIC, CATEGORICAL, "Default").getStages()
    assert not any(type(stage).__name__ == "StandardScaler" for stage in tree_stages)


def test_vector_mode_skips_preprocessing(zoo):
    pipeline = build_pipeline(
        zoo["gbt"], NUMERIC, CATEGORICAL, "Default", weight_col="class_weight", vector_col="features_vec"
    )
    assert len(pipeline.getStages()) == 1
    assert pipeline.getStages()[-1].getFeaturesCol() == "features_vec"


def test_param_grid_size_matches(zoo):
    pipeline = build_pipeline(zoo["gbt"], NUMERIC, CATEGORICAL, "Default")
    grid = build_param_grid(pipeline, {"maxIter": [10, 20], "maxDepth": [3, 4, 5]})
    assert len(grid) == 6


def test_set_classifier_params(zoo):
    pipeline = build_pipeline(zoo["gbt"], NUMERIC, CATEGORICAL, "Default")
    set_classifier_params(pipeline, {"maxIter": 7, "maxDepth": 2})
    classifier = pipeline.getStages()[-1]
    assert classifier.getMaxIter() == 7
    assert classifier.getMaxDepth() == 2


def test_external_stages_replace_preprocessing(zoo):
    from pyspark.ml.feature import SQLTransformer

    external = [SQLTransformer(statement="SELECT *, Age AS features FROM __THIS__")]
    pipeline = build_pipeline(
        zoo["gbt"], NUMERIC, CATEGORICAL, "Default", weight_col="class_weight", external_stages=external
    )
    stages = pipeline.getStages()
    assert len(stages) == 2
    assert isinstance(stages[0], SQLTransformer)
    assert stages[-1].getFeaturesCol() == "features"
