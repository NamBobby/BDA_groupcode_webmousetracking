"""SparkSession factory with anti-OOM defaults."""
import os
from typing import Dict, Any
from pyspark.sql import SparkSession


def get_spark(app_name: str = "mouse-tracking", cfg: Dict[str, Any] | None = None) -> SparkSession:
    """Create or reuse a SparkSession configured for low-memory local/VM runs."""
    scfg = (cfg or {}).get("spark", {})
    master = scfg.get("master", "local[2]")
    driver_mem = scfg.get("driver_memory", "2g")
    shuffle_parts = str(scfg.get("shuffle_partitions", 8))
    compression = scfg.get("compression", "snappy")

    builder = (
        SparkSession.builder
        .master(master)
        .appName(app_name)
        .config("spark.driver.memory", driver_mem)
        .config("spark.sql.shuffle.partitions", shuffle_parts)
        .config("spark.sql.parquet.compression.codec", compression)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
    )
    local_dir = os.environ.get("SPARK_LOCAL_DIR")
    if local_dir:
        builder = builder.config("spark.local.dir", local_dir)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
