"""Ingest web_demo CSV logs into Data Contract v1.0 mouse_events DataFrame."""
from pyspark.sql import DataFrame, SparkSession, Window, functions as F

from src.common.schemas import MOUSE_EVENTS_SCHEMA


def ingest_web_csv(
    spark: SparkSession,
    csv_path: str,
    session_id: str,
    cfg: dict,
) -> DataFrame:
    """Read a single web_demo CSV file and transform it to MOUSE_EVENTS_SCHEMA."""
    etl_cfg = cfg["etl"]
    idle_gap_ms = int(etl_cfg.get("idle_gap_ms", 5000))

    raw = (
        spark.read.option("header", True)
        .csv(csv_path)
        .withColumn("_raw_order", F.monotonically_increasing_id())
    )

    df = (
        raw.withColumn("ts_ms", F.greatest(F.lit(0), F.col("ts_ms").cast("long")))
        .withColumn("x", F.greatest(F.lit(0), F.col("x").cast("int")))
        .withColumn("y", F.greatest(F.lit(0), F.col("y").cast("int")))
        .withColumn("viewport_w", F.greatest(F.lit(1), F.col("viewport_w").cast("int")))
        .withColumn("viewport_h", F.greatest(F.lit(1), F.col("viewport_h").cast("int")))
        .withColumn("session_id", F.lit(session_id))
        .withColumn("user_id", F.lit(session_id))
    )

    w_dedup = Window.partitionBy("session_id", "ts_ms", "x", "y", "state").orderBy("_raw_order")
    df = df.withColumn("_rn", F.row_number().over(w_dedup)).filter(F.col("_rn") == 1).drop("_rn")

    w_ord = Window.partitionBy("session_id").orderBy("ts_ms", "_raw_order")
    df = df.withColumn("seq", F.row_number().over(w_ord) - F.lit(1))

    df = (
        df.withColumn("x_norm", F.least(F.lit(1.0), F.greatest(F.lit(0.0), F.col("x") / F.col("viewport_w"))))
        .withColumn("y_norm", F.least(F.lit(1.0), F.greatest(F.lit(0.0), F.col("y") / F.col("viewport_h"))))
    )

    w_cum = Window.partitionBy("session_id").orderBy("ts_ms", "seq").rowsBetween(Window.unboundedPreceding, 0)
    df = (
        df.withColumn("_prev_ts", F.lag("ts_ms", 1).over(Window.partitionBy("session_id").orderBy("ts_ms", "seq")))
        .withColumn("_new_sub", F.when((F.col("ts_ms") - F.col("_prev_ts")) > idle_gap_ms, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("sub_session_id", (F.sum("_new_sub").over(w_cum) + F.lit(1)).cast("int"))
        .withColumn("_prev_rel", F.lag(F.when(F.col("state") == "Released", F.lit(1)).otherwise(F.lit(0)), 1, 0).over(Window.partitionBy("session_id").orderBy("ts_ms", "seq")))
        .withColumn("_act_raw", (F.sum("_prev_rel").over(w_cum) + F.lit(1)).cast("long"))
    )

    w_act = Window.partitionBy("session_id", "_act_raw")
    df = (
        df.withColumn("_has_rel", F.max(F.when(F.col("state") == "Released", F.lit(1)).otherwise(F.lit(0))).over(w_act))
        .withColumn("action_id", F.when(F.col("_has_rel") == 1, F.col("_act_raw")).otherwise(F.lit(None).cast("long")))
    )

    out = df.select(
        F.lit("web_demo").alias("source"),
        "user_id",
        "session_id",
        F.lit("web").alias("session_type"),
        "sub_session_id",
        "action_id",
        "seq",
        "ts_ms",
        "x",
        "y",
        "x_norm",
        "y_norm",
        "viewport_w",
        "viewport_h",
        "button",
        "state",
        F.lit(-1).cast("int").alias("label"),
        F.lit("demo").alias("split"),
        F.lit(cfg.get("ingest_version", "v1.0")).alias("ingest_version"),
    )
    return spark.createDataFrame(out.rdd, MOUSE_EVENTS_SCHEMA)
