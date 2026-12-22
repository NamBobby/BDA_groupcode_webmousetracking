"""Run PySpark mouse-tracking workloads to collect real Job Traces (Data Contract v1.0)."""
import argparse
import datetime as dt
import json
import os
import platform
import tempfile
import threading
import time
from typing import Callable, List

import psutil
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from src.common.config import PROJECT_ROOT, load_config
from src.common.schemas import JOB_TRACES_SCHEMA
from src.common.spark_session import get_spark
from src.features.heatmap import compute_heatmap_grid
from src.features.window_features import FEATURE_COLS, extract_action_features


class ResourceMonitor:
    """Sample process-tree RSS and CPU time (driver + Spark JVM)."""
    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.proc = psutil.Process(os.getpid())
        self.peak_rss = 0
        self._stop = False
        self._cpu0 = 0.0
        self._t0 = 0.0

    def _tree_cpu(self) -> float:
        total = 0.0
        for p in [self.proc] + self.proc.children(recursive=True):
            try:
                ct = p.cpu_times()
                total += ct.user + ct.system
            except Exception:
                pass
        return total

    def _tree_rss(self) -> int:
        total = 0
        for p in [self.proc] + self.proc.children(recursive=True):
            try:
                total += p.memory_info().rss
            except Exception:
                pass
        return total

    def __enter__(self):
        self._t0 = time.perf_counter()
        self._cpu0 = self._tree_cpu()
        self.peak_rss = self._tree_rss()
        def loop():
            while not self._stop:
                self.peak_rss = max(self.peak_rss, self._tree_rss())
                time.sleep(self.interval)
        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *args):
        self._stop = True
        self._th.join()
        self.jct_sec = max(0.01, time.perf_counter() - self._t0)
        cpu_delta = max(0.0, self._tree_cpu() - self._cpu0)
        self.cpu_cores_avg = max(0.05, cpu_delta / self.jct_sec)
        self.ram_peak_mb = self.peak_rss / (1024 * 1024)


def _dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return max(0.1, total / (1024 * 1024))


def collect_traces(cfg: dict, fractions: List[float], reps: int) -> None:
    spark = get_spark("trace-runner", cfg)
    cap = cfg["cluster_capacity"]
    c_cpu = float(cap["cpu_cores"])
    c_ram = float(cap["ram_mb"])
    c_dsk = float(cap["disk_mb"])
    host_profile = f"{platform.machine()}_{os.cpu_count()}c"

    curated_path = cfg["paths"]["curated_mouse_events"]
    feat_path = cfg["paths"]["action_features"]

    workloads: List[tuple[str, str, dict, Callable[[float, str], int]]] = []

    def run_eda(frac: float, tmp: str) -> int:
        df = spark.read.parquet(curated_path).sample(False, frac, seed=42)
        out = df.groupBy("source", "split", "label").count()
        out.write.mode("overwrite").parquet(os.path.join(tmp, "eda"))
        return df.count()

    def run_heatmap(frac: float, tmp: str) -> int:
        df = spark.read.parquet(curated_path).sample(False, frac, seed=42)
        grid = compute_heatmap_grid(df, bins=50)
        grid.write.mode("overwrite").parquet(os.path.join(tmp, "hm"))
        return grid.count()

    def run_winfeat(frac: float, tmp: str) -> int:
        df = spark.read.parquet(curated_path).sample(False, frac, seed=42)
        f = extract_action_features(df, min_len=10, max_len=128)
        f.write.mode("overwrite").parquet(os.path.join(tmp, "wf"))
        return f.count()

    def run_rf(frac: float, tmp: str) -> int:
        df = spark.read.parquet(feat_path).filter(F.col("split") == "train").sample(False, frac, seed=42)
        va = VectorAssembler(inputCols=FEATURE_COLS, outputCol="fr", handleInvalid="keep")
        sc = StandardScaler(inputCol="fr", outputCol="features")
        rf = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=30, maxDepth=6, seed=42)
        m = Pipeline(stages=[va, sc, rf]).fit(df)
        m.write().overwrite().save(os.path.join(tmp, "rf"))
        return df.count()

    def run_kmeans(frac: float, tmp: str) -> int:
        df = spark.read.parquet(feat_path).filter(F.col("split") == "train").sample(False, frac, seed=42)
        va = VectorAssembler(inputCols=FEATURE_COLS, outputCol="fr", handleInvalid="keep")
        sc = StandardScaler(inputCol="fr", outputCol="features")
        km = KMeans(featuresCol="features", k=3, seed=42)
        m = Pipeline(stages=[va, sc, km]).fit(df)
        m.write().overwrite().save(os.path.join(tmp, "km"))
        return df.count()

    workloads = [
        ("light", "eda_count", {}, run_eda),
        ("light", "heatmap_50x50", {"bins": 50}, run_heatmap),
        ("medium", "window_features", {"min_len": 10, "max_len": 128}, run_winfeat),
        ("heavy", "train_rf", {"numTrees": 30, "maxDepth": 6}, run_rf),
        ("heavy", "train_kmeans", {"k": 3}, run_kmeans),
    ]

    records = []
    job_idx = 1
    with tempfile.TemporaryDirectory() as tmpdir:
        for rep in range(1, reps + 1):
            for frac in fractions:
                for jtype, wname, params, fn in workloads:
                    jid = f"j{job_idx:04d}"
                    job_idx += 1
                    sub_tmp = os.path.join(tmpdir, jid)
                    os.makedirs(sub_tmp, exist_ok=True)
                    start_ts = dt.datetime.now(dt.timezone.utc)
                    status = "SUCCESS"
                    in_rows = 0
                    with ResourceMonitor() as mon:
                        try:
                            in_rows = int(fn(frac, sub_tmp))
                        except Exception as e:
                            status = "FAILED"
                            print(f"[trace_runner] {jid} ({wname}) failed: {e}")
                    end_ts = dt.datetime.now(dt.timezone.utc)
                    disk_mb = _dir_size_mb(sub_tmp)
                    cpu_norm = min(1.0, max(0.02, mon.cpu_cores_avg / c_cpu))
                    ram_norm = min(1.0, max(0.05, mon.ram_peak_mb / c_ram))
                    disk_norm = min(1.0, max(0.01, disk_mb / c_dsk))
                    records.append((
                        jid,
                        jtype,
                        wname,
                        float(frac),
                        json.dumps(params),
                        in_rows,
                        int(disk_mb * 1024 * 1024),
                        cfg["spark"]["master"],
                        cfg["spark"]["driver_memory"],
                        int(cfg["spark"]["shuffle_partitions"]),
                        host_profile,
                        start_ts,
                        end_ts,
                        round(mon.jct_sec, 3),
                        round(mon.cpu_cores_avg, 3),
                        round(mon.ram_peak_mb, 1),
                        round(disk_mb, 2),
                        round(cpu_norm, 4),
                        round(ram_norm, 4),
                        round(disk_norm, 4),
                        status,
                        rep,
                        None,
                    ))
                    print(f"[trace_runner] {jid} {wname} frac={frac} rep={rep}: JCT={mon.jct_sec:.2f}s CPU={cpu_norm:.2f} RAM={ram_norm:.2f}")

    out_df = spark.createDataFrame(records, schema=JOB_TRACES_SCHEMA)
    out_dir = cfg["paths"]["job_traces"]
    out_df.write.mode("overwrite").parquet(out_dir)
    print(f"[trace_runner] wrote {len(records)} job traces to {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Collect real PySpark Job Traces")
    p.add_argument("--config", default=None)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    p.add_argument("--reps", type=int, default=2)
    args = p.parse_args()
    cfg = load_config(args.config)
    collect_traces(cfg, fractions=args.fractions, reps=args.reps)


if __name__ == "__main__":
    main()
