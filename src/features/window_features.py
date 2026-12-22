"""Extract per-action kinematic features using PySpark Window Functions."""
import argparse
from pyspark.sql import DataFrame, Window, functions as F

from src.common.config import load_config
from src.common.spark_session import get_spark

FEATURE_COLS = [
    "n_points",
    "dur_ms",
    "path_len",
    "e2e_dist",
    "straightness",
    "v_mean",
    "v_std",
    "v_max",
    "a_abs_mean",
    "a_max",
    "jerk_abs_mean",
    "turn_mean",
    "turn_std",
    "curv_mean",
    "dt_mean_ms",
    "dt_std_ms",
]


def extract_action_features(
    df: DataFrame,
    min_len: int = 10,
    max_len: int = 128,
    allowed_labels: tuple[int, ...] = (0, 1),
) -> DataFrame:
    """Compute velocity, acceleration, jerk, turn angle, curvature per action."""
    events = df.filter(F.col("action_id").isNotNull() & F.col("label").isin(*allowed_labels))

    w = Window.partitionBy("source", "session_id", "action_id").orderBy("ts_ms", "seq")
    w_act = Window.partitionBy("source", "session_id", "action_id")

    d = (
        events.withColumn("_px", F.lag("x_norm", 1).over(w))
        .withColumn("_py", F.lag("y_norm", 1).over(w))
        .withColumn("_pt", F.lag("ts_ms", 1).over(w))
        .withColumn("_dt_ms", F.when(F.col("_pt").isNotNull(), F.greatest(F.col("ts_ms") - F.col("_pt"), F.lit(1))))
        .withColumn("_dt_s", F.col("_dt_ms") / F.lit(1000.0))
        .withColumn("_dx", F.col("x_norm") - F.col("_px"))
        .withColumn("_dy", F.col("y_norm") - F.col("_py"))
        .withColumn("_dist", F.sqrt(F.col("_dx") ** 2 + F.col("_dy") ** 2))
        .withColumn("_v", F.when(F.col("_dt_s").isNotNull(), F.col("_dist") / F.col("_dt_s")))
        .withColumn("_pv", F.lag("_v", 1).over(w))
        .withColumn("_a", F.when(F.col("_pv").isNotNull(), (F.col("_v") - F.col("_pv")) / F.col("_dt_s")))
        .withColumn("_pa", F.lag("_a", 1).over(w))
        .withColumn("_jerk", F.when(F.col("_pa").isNotNull(), (F.col("_a") - F.col("_pa")) / F.col("_dt_s")))
        .withColumn("_ang", F.when(F.col("_dx").isNotNull(), F.atan2(F.col("_dy"), F.col("_dx"))))
        .withColumn("_pang", F.lag("_ang", 1).over(w))
        .withColumn(
            "_turn",
            F.when(
                F.col("_pang").isNotNull(),
                F.abs(F.atan2(F.sin(F.col("_ang") - F.col("_pang")), F.cos(F.col("_ang") - F.col("_pang")))),
            ),
        )
        .withColumn("_curv", F.when(F.col("_turn").isNotNull(), F.col("_turn") / F.greatest(F.col("_dist"), F.lit(1e-6))))
        .withColumn("_sx", F.first("x_norm").over(w_act))
        .withColumn("_sy", F.first("y_norm").over(w_act))
        .withColumn("_ex", F.last("x_norm").over(w_act))
        .withColumn("_ey", F.last("y_norm").over(w_act))
    )

    agg = (
        d.groupBy("source", "user_id", "session_id", "action_id", "label", "split")
        .agg(
            F.count("*").cast("double").alias("n_points"),
            (F.max("ts_ms") - F.min("ts_ms")).cast("double").alias("dur_ms"),
            F.sum(F.coalesce("_dist", F.lit(0.0))).alias("path_len"),
            F.sqrt((F.first("_ex") - F.first("_sx")) ** 2 + (F.first("_ey") - F.first("_sy")) ** 2).alias("e2e_dist"),
            F.mean("_v").alias("v_mean"),
            F.stddev("_v").alias("v_std"),
            F.max("_v").alias("v_max"),
            F.mean(F.abs("_a")).alias("a_abs_mean"),
            F.max(F.abs("_a")).alias("a_max"),
            F.mean(F.abs("_jerk")).alias("jerk_abs_mean"),
            F.mean("_turn").alias("turn_mean"),
            F.stddev("_turn").alias("turn_std"),
            F.mean("_curv").alias("curv_mean"),
            F.mean("_dt_ms").alias("dt_mean_ms"),
            F.stddev("_dt_ms").alias("dt_std_ms"),
        )
        .filter((F.col("n_points") >= min_len) & (F.col("n_points") <= max_len))
        .withColumn("straightness", F.least(F.lit(1.0), F.col("e2e_dist") / F.greatest(F.col("path_len"), F.lit(1e-6))))
        .na.fill(0.0, subset=FEATURE_COLS)
    )
    return agg


def main():
    p = argparse.ArgumentParser(description="Extract per-action features with Spark Window functions")
    p.add_argument("--config", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    spark = get_spark("window-features", cfg)
    etl_cfg = cfg["etl"]

    df = spark.read.parquet(cfg["paths"]["curated_mouse_events"])
    feat = extract_action_features(
        df,
        min_len=int(etl_cfg.get("min_action_len", 10)),
        max_len=int(etl_cfg.get("max_action_len", 128)),
    )

    out_dir = cfg["paths"]["action_features"]
    feat.write.mode("overwrite").partitionBy("split").parquet(out_dir)
    n = spark.read.parquet(out_dir).count()
    print(f"[window_features] wrote {n} action feature rows to {out_dir}")


if __name__ == "__main__":
    main()
