"""Contract tests for curated mouse_events Parquet (Data Contract v1.0)."""
import os
import pytest
from pyspark.sql import functions as F

from src.common.config import load_config
from src.common.schemas import MOUSE_EVENTS_SCHEMA, validate_mouse_events
from src.common.spark_session import get_spark


@pytest.fixture(scope="module")
def spark_and_df():
    cfg = load_config()
    curated_dir = cfg["paths"]["curated_mouse_events"]
    if not os.path.exists(curated_dir):
        pytest.skip(f"Curated Parquet not found at {curated_dir}; run ingest + generate_bots first.")
    spark = get_spark("test-contract", cfg)
    df = spark.read.parquet(curated_dir)
    return spark, df


def test_schema_matches_contract(spark_and_df):
    _, df = spark_and_df
    assert set(df.columns) == set(MOUSE_EVENTS_SCHEMA.names)
    actual_types = {f.name: f.dataType for f in df.schema.fields}
    for f in MOUSE_EVENTS_SCHEMA.fields:
        assert actual_types[f.name] == f.dataType, f"Type mismatch for {f.name}"


def test_validate_mouse_events_passes(spark_and_df):
    _, df = spark_and_df
    stats = validate_mouse_events(df, check_balance=True)
    assert stats["total_rows"] > 0
    assert 0.35 <= stats["train_bot_row_ratio"] <= 0.65


def test_sources_and_labels(spark_and_df):
    _, df = spark_and_df
    sources = {r["source"] for r in df.select("source").distinct().collect()}
    assert {"sapimouse", "bot_bezier", "bot_humancurve"}.issubset(sources)
    bad_human = df.filter((F.col("source") == "sapimouse") & (F.col("label") != 0)).count()
    bad_bot = df.filter(F.col("source").isin("bot_bezier", "bot_humancurve") & (F.col("label") != 1)).count()
    assert bad_human == 0
    assert bad_bot == 0
