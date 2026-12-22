"""Aggregate normalized mouse coordinates into a 50x50 heatmap grid on Spark."""
import argparse
from pyspark.sql import DataFrame, functions as F

from src.common.config import load_config
from src.common.spark_session import get_spark


def compute_heatmap_grid(df: DataFrame, bins: int = 50) -> DataFrame:
    """Bin (x_norm, y_norm) into [0, bins-1]^2 per (source, label) on Spark."""
    binned = (
        df.filter(F.col("label").isin(0, 1))
        .withColumn("bin_x", F.least(F.lit(bins - 1), F.greatest(F.lit(0), F.floor(F.col("x_norm") * bins).cast("int"))))
        .withColumn("bin_y", F.least(F.lit(bins - 1), F.greatest(F.lit(0), F.floor(F.col("y_norm") * bins).cast("int"))))
    )
    return binned.groupBy("source", "label", "bin_x", "bin_y").agg(F.count("*").alias("event_count"))


def main():
    p = argparse.ArgumentParser(description="Compute 50x50 heatmap grid Parquet on Spark")
    p.add_argument("--config", default=None)
    p.add_argument("--bins", type=int, default=50)
    args = p.parse_args()

    cfg = load_config(args.config)
    spark = get_spark("heatmap-grid", cfg)
    df = spark.read.parquet(cfg["paths"]["curated_mouse_events"])
    grid = compute_heatmap_grid(df, bins=args.bins)

    out_dir = cfg["paths"]["heatmap_grid"]
    grid.write.mode("overwrite").parquet(out_dir)
    n = spark.read.parquet(out_dir).count()
    print(f"[heatmap] wrote {n} grid cells to {out_dir}")


if __name__ == "__main__":
    main()
