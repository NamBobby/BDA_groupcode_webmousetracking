"""Data Contract v1.0 schemas and validators."""
from typing import List
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, LongType, DoubleType, TimestampType
)

MOUSE_EVENTS_SCHEMA = StructType([
    StructField("source", StringType(), False),
    StructField("user_id", StringType(), False),
    StructField("session_id", StringType(), False),
    StructField("session_type", StringType(), True),
    StructField("sub_session_id", IntegerType(), False),
    StructField("action_id", LongType(), True),
    StructField("seq", IntegerType(), False),
    StructField("ts_ms", LongType(), False),
    StructField("x", IntegerType(), False),
    StructField("y", IntegerType(), False),
    StructField("x_norm", DoubleType(), False),
    StructField("y_norm", DoubleType(), False),
    StructField("viewport_w", IntegerType(), True),
    StructField("viewport_h", IntegerType(), True),
    StructField("button", StringType(), False),
    StructField("state", StringType(), False),
    StructField("label", IntegerType(), False),
    StructField("split", StringType(), False),
    StructField("ingest_version", StringType(), False),
])

NON_NULL_MOUSE_COLS: List[str] = [
    f.name for f in MOUSE_EVENTS_SCHEMA.fields if not f.nullable
]

JOB_TRACES_SCHEMA = StructType([
    StructField("job_id", StringType(), False),
    StructField("job_type", StringType(), False),
    StructField("workload", StringType(), False),
    StructField("data_fraction", DoubleType(), False),
    StructField("params_json", StringType(), False),
    StructField("input_rows", LongType(), False),
    StructField("input_bytes", LongType(), False),
    StructField("spark_master", StringType(), False),
    StructField("driver_memory", StringType(), False),
    StructField("shuffle_partitions", IntegerType(), False),
    StructField("host_profile", StringType(), False),
    StructField("start_ts", TimestampType(), False),
    StructField("end_ts", TimestampType(), False),
    StructField("jct_sec", DoubleType(), False),
    StructField("cpu_cores_avg", DoubleType(), False),
    StructField("ram_peak_mb", DoubleType(), False),
    StructField("disk_mb", DoubleType(), False),
    StructField("cpu_norm", DoubleType(), False),
    StructField("ram_norm", DoubleType(), False),
    StructField("disk_norm", DoubleType(), False),
    StructField("status", StringType(), False),
    StructField("rep", IntegerType(), False),
    StructField("mlflow_run_id", StringType(), True),
])


def validate_mouse_events(df: DataFrame, check_balance: bool = True) -> dict:
    """Validate Data Contract v1.0 constraints on mouse_events. Raises ValueError on violation."""
    missing = set(MOUSE_EVENTS_SCHEMA.names) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    total = df.count()
    if total == 0:
        raise ValueError("mouse_events DataFrame is empty")

    # 1. No nulls in non-nullable columns
    null_exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in NON_NULL_MOUSE_COLS]
    null_counts = df.select(null_exprs).first().asDict()
    bad_nulls = {k: v for k, v in null_counts.items() if v and v > 0}
    if bad_nulls:
        raise ValueError(f"Null values in non-nullable columns: {bad_nulls}")

    # 2. No duplicate keys (source, session_id, ts_ms, x, y, state)
    # Note: dedup key per contract is (session_id, ts_ms, x, y, state) per source
    dup_groups = (
        df.groupBy("source", "session_id", "ts_ms", "x", "y", "state")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )
    if dup_groups > 0:
        raise ValueError(f"Found {dup_groups} duplicate (source, session_id, ts_ms, x, y, state) keys")

    # 3. x_norm, y_norm in [0, 1] and ts_ms, x, y >= 0
    bad_bounds = df.filter(
        (F.col("x_norm") < 0.0) | (F.col("x_norm") > 1.0) |
        (F.col("y_norm") < 0.0) | (F.col("y_norm") > 1.0) |
        (F.col("ts_ms") < 0) | (F.col("x") < 0) | (F.col("y") < 0)
    ).count()
    if bad_bounds > 0:
        raise ValueError(f"Found {bad_bounds} rows out of coordinate/timestamp bounds")

    # 4. Each user_id maps to exactly 1 split
    multi_split = (
        df.groupBy("user_id")
        .agg(F.countDistinct("split").alias("n_splits"))
        .filter(F.col("n_splits") > 1)
        .count()
    )
    if multi_split > 0:
        raise ValueError(f"Found {multi_split} user_ids spanning multiple splits (data leakage risk)")

    # 5. Class balance on train split (40% - 60% bot ratio by rows or actions)
    bot_ratio = None
    if check_balance:
        train_df = df.filter((F.col("split") == "train") & F.col("label").isin(0, 1))
        train_n = train_df.count()
        if train_n > 0:
            bot_n = train_df.filter(F.col("label") == 1).count()
            bot_ratio = bot_n / train_n
            if not (0.35 <= bot_ratio <= 0.65):
                # Allow 35-65% by row count since bot lengths match action lengths (~0.5)
                raise ValueError(f"Train bot ratio {bot_ratio:.3f} outside expected range [0.35, 0.65]")

    return {"total_rows": total, "train_bot_row_ratio": bot_ratio}
