"""Ingest SapiMouse raw CSVs into curated mouse_events Parquet (Data Contract v1.0)."""
import argparse
from pyspark.sql import DataFrame, Window, functions as F

from src.common.config import load_config
from src.common.schemas import MOUSE_EVENTS_SCHEMA, validate_mouse_events
from src.common.spark_session import get_spark


def _assign_split(df: DataFrame, train_ratio: float) -> DataFrame:
    """Deterministic user-level 70/30 split via xxhash64."""
    threshold = int(round(train_ratio * 100))
    return df.withColumn(
        "split",
        F.when((F.abs(F.xxhash64("user_id")) % 100) < threshold, F.lit("train")).otherwise(F.lit("test")),
    )


def _sample_users(df: DataFrame, sample_frac: float, seed: int) -> DataFrame:
    """Sample users deterministically while preserving both train and test splits."""
    if sample_frac >= 1.0:
        return df
    users = [r["user_id"] for r in df.select("user_id", "split").distinct().collect()]
    train_u = sorted([r["user_id"] for r in df.filter(F.col("split") == "train").select("user_id").distinct().collect()])
    test_u = sorted([r["user_id"] for r in df.filter(F.col("split") == "test").select("user_id").distinct().collect()])
    n_tr = max(1, int(round(len(train_u) * sample_frac)))
    n_te = max(1, int(round(len(test_u) * sample_frac)))
    keep = set(train_u[:n_tr] + test_u[:n_te])
    return df.filter(F.col("user_id").isin(keep))


def ingest_sapimouse(cfg: dict, sample_frac: float | None = None, validate: bool = True) -> DataFrame:
    """Read SapiMouse raw CSVs, clean, segment sub-sessions/actions, and return DataFrame."""
    spark = get_spark("ingest-sapimouse", cfg)
    etl_cfg = cfg["etl"]
    frac = sample_frac if sample_frac is not None else float(etl_cfg.get("sample_frac", 1.0))
    raw_dir = cfg["paths"]["raw_sapimouse"]

    raw = (
        spark.read.option("header", True)
        .csv(f"{raw_dir}/user*/session_*.csv")
        .withColumn("_path", F.input_file_name())
        .withColumn("_raw_order", F.monotonically_increasing_id())
    )

    df = (
        raw.withColumn("_u_num", F.regexp_extract("_path", r"/user(\d+)/", 1).cast("int"))
        .withColumn("user_id", F.format_string("u%03d", F.col("_u_num")))
        .withColumn("_fname", F.regexp_extract("_path", r"/(session_[^/]+)\.csv$", 1))
        .withColumn("session_id", F.concat_ws("_", F.col("user_id"), F.regexp_replace("_fname", r"^session_", "")))
        .withColumn("session_type", F.regexp_extract("_fname", r"_(\d+min)$", 1))
        .withColumn("_ts_raw", F.col("client timestamp").cast("long"))
        .withColumn("x", F.col("x").cast("int"))
        .withColumn("y", F.col("y").cast("int"))
        .filter(
            F.col("_ts_raw").isNotNull() & F.col("x").isNotNull() & F.col("y").isNotNull()
            & (F.col("x") >= 0) & (F.col("y") >= 0)
        )
    )

    df = _assign_split(df, float(etl_cfg.get("train_ratio", 0.7)))
    df = _sample_users(df, frac, int(cfg.get("seed", 42)))

    # Normalize ts_ms relative to session start (>= 0)
    w_ses = Window.partitionBy("session_id")
    df = df.withColumn("ts_ms", F.col("_ts_raw") - F.min("_ts_raw").over(w_ses))

    # Deduplicate by (session_id, ts_ms, x, y, state) keeping first occurrence
    w_dedup = Window.partitionBy("session_id", "ts_ms", "x", "y", "state").orderBy("_raw_order")
    df = df.withColumn("_rn", F.row_number().over(w_dedup)).filter(F.col("_rn") == 1).drop("_rn")

    # Assign monotonic seq per session
    w_order = Window.partitionBy("session_id").orderBy("ts_ms", "_raw_order")
    df = df.withColumn("seq", F.row_number().over(w_order) - F.lit(1))

    # Min-max normalize coordinates per session, clipped to [0, 1]
    df = (
        df.withColumn("_min_x", F.min("x").over(w_ses))
        .withColumn("_max_x", F.max("x").over(w_ses))
        .withColumn("_min_y", F.min("y").over(w_ses))
        .withColumn("_max_y", F.max("y").over(w_ses))
        .withColumn("x_norm", F.least(F.lit(1.0), F.greatest(F.lit(0.0), (F.col("x") - F.col("_min_x")) / F.greatest(F.col("_max_x") - F.col("_min_x"), F.lit(1)))))
        .withColumn("y_norm", F.least(F.lit(1.0), F.greatest(F.lit(0.0), (F.col("y") - F.col("_min_y")) / F.greatest(F.col("_max_y") - F.col("_min_y"), F.lit(1)))))
    )

    # Sub-session segmentation (idle_gap > 5000 ms) and action segmentation (ends at Released)
    idle_gap_ms = int(etl_cfg.get("idle_gap_ms", 5000))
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
        F.lit("sapimouse").alias("source"),
        "user_id",
        "session_id",
        "session_type",
        "sub_session_id",
        "action_id",
        "seq",
        "ts_ms",
        "x",
        "y",
        "x_norm",
        "y_norm",
        F.lit(None).cast("int").alias("viewport_w"),
        F.lit(None).cast("int").alias("viewport_h"),
        "button",
        "state",
        F.lit(0).cast("int").alias("label"),
        "split",
        F.lit(cfg.get("ingest_version", "v1.0")).alias("ingest_version"),
    )

    out = spark.createDataFrame(out.rdd, MOUSE_EVENTS_SCHEMA)
    if validate:
        stats = validate_mouse_events(out, check_balance=False)
        print(f"[ingest_sapimouse] validated: {stats}")
    return out


def main():
    p = argparse.ArgumentParser(description="Ingest SapiMouse raw CSVs to Parquet")
    p.add_argument("--config", default=None)
    p.add_argument("--sample-frac", type=float, default=None)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    df = ingest_sapimouse(cfg, sample_frac=args.sample_frac, validate=True)
    out_dir = args.output or cfg["paths"]["curated_mouse_events"]
    (
        df.write.mode("overwrite")
        .partitionBy("source")
        .parquet(out_dir)
    )
    print(f"[ingest_sapimouse] wrote Parquet to {out_dir}")


if __name__ == "__main__":
    main()
