"""Tests for feature extraction, heatmap grid, and saved MLlib classifier."""
import os
import pytest
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark
from src.features.window_features import FEATURE_COLS


@pytest.fixture(scope="module")
def spark_and_cfg():
    cfg = load_config()
    if not os.path.exists(cfg["paths"]["action_features"]):
        pytest.skip("action_features not found; run window_features first.")
    return get_spark("test-ml-pipeline", cfg), cfg


def test_action_features_clean(spark_and_cfg):
    spark, cfg = spark_and_cfg
    df = spark.read.parquet(cfg["paths"]["action_features"])
    assert df.count() > 0
    bad = df.select([F.sum((F.col(c).isNull() | F.isnan(c)).cast("int")).alias(c) for c in FEATURE_COLS]).first().asDict()
    assert all(v == 0 for v in bad.values()), f"Null/NaN features found: {bad}"


def test_heatmap_grid_bounds(spark_and_cfg):
    spark, cfg = spark_and_cfg
    hm = spark.read.parquet(cfg["paths"]["heatmap_grid"])
    assert hm.count() > 0
    oob = hm.filter((F.col("bin_x") < 0) | (F.col("bin_x") >= 50) | (F.col("bin_y") < 0) | (F.col("bin_y") >= 50)).count()
    assert oob == 0


def test_saved_classifier_loads_and_predicts(spark_and_cfg):
    spark, cfg = spark_and_cfg
    model_dir = PROJECT_ROOT / "models" / "best_classifier"
    assert model_dir.exists(), "models/best_classifier not found"
    model = PipelineModel.load(str(model_dir))
    test_df = spark.read.parquet(cfg["paths"]["action_features"]).filter(F.col("split") == "test").limit(50)
    preds = model.transform(test_df)
    assert "prediction" in preds.columns and preds.count() > 0
