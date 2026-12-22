"""Run SJF vs Tetris vs DJSF experiments on collected job_traces and log to MLflow."""
import argparse
import json
import random
from typing import List

import mlflow
from pyspark.sql import functions as F

from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark
from src.scheduler.models import JobSpec
from src.scheduler.simulator import simulate


def _load_jobs(cfg: dict, min_batch: int = 60, seed: int = 42) -> List[JobSpec]:
    """Load median-per-(workload, data_fraction) traces and optionally tile to min_batch jobs."""
    spark = get_spark("scheduler-experiments", cfg)
    df = spark.read.parquet(cfg["paths"]["job_traces"]).filter(F.col("status") == "SUCCESS")
    rows = (
        df.groupBy("workload", "data_fraction")
        .agg(
            F.expr("percentile_approx(jct_sec, 0.5)").alias("jct_r"),
            F.expr("percentile_approx(cpu_norm, 0.5)").alias("cpu_norm"),
            F.expr("percentile_approx(ram_norm, 0.5)").alias("ram_norm"),
            F.expr("percentile_approx(disk_norm, 0.5)").alias("disk_norm"),
        )
        .orderBy("workload", "data_fraction")
        .collect()
    )
    base_jobs = [
        JobSpec(
            job_id=f"{r['workload']}_{r['data_fraction']}",
            jct_r=float(r["jct_r"]),
            jct_p=float(r["jct_r"]),
            cpu_norm=float(r["cpu_norm"]),
            ram_norm=float(r["ram_norm"]),
            disk_norm=float(r["disk_norm"]),
        )
        for r in rows
    ]
    if not base_jobs:
        raise ValueError("No SUCCESS traces found in job_traces.")

    # Replicate with slight jitter if base_jobs < min_batch so packing/k-means has realistic batch size
    if len(base_jobs) >= min_batch:
        return base_jobs
    rng = random.Random(seed)
    tiled = []
    idx = 0
    while len(tiled) < min_batch:
        b = base_jobs[idx % len(base_jobs)]
        jitter = rng.uniform(0.9, 1.1)
        tiled.append(JobSpec(
            job_id=f"{b.job_id}_b{idx}",
            jct_r=round(b.jct_r * jitter, 4),
            jct_p=round(b.jct_r * jitter, 4),
            cpu_norm=b.cpu_norm,
            ram_norm=b.ram_norm,
            disk_norm=b.disk_norm,
        ))
        idx += 1
    return tiled


def _apply_noise(jobs: List[JobSpec], eps: float, seed: int) -> List[JobSpec]:
    if eps <= 0.0:
        return [JobSpec(j.job_id, j.jct_r, j.jct_r, j.cpu_norm, j.ram_norm, j.disk_norm) for j in jobs]
    rng = random.Random(seed)
    return [
        JobSpec(
            j.job_id,
            j.jct_r,
            max(0.01, j.jct_r * (1.0 + rng.uniform(-eps, eps))),
            j.cpu_norm,
            j.ram_norm,
            j.disk_norm,
        )
        for j in jobs
    ]


def run_experiments(cfg: dict, g_values: List[int], eps_values: List[float], min_batch: int = 60) -> None:
    seed = int(cfg.get("seed", 42))
    base_jobs = _load_jobs(cfg, min_batch=min_batch, seed=seed)

    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("scheduler_sim")

    for eps in eps_values:
        batch = _apply_noise(base_jobs, eps, seed)
        for policy in ["sjf", "tetris"]:
            res = simulate(batch, policy)
            with mlflow.start_run(run_name=f"{policy}_eps{eps}"):
                mlflow.log_params({"policy": policy, "eps": eps, "n_jobs": len(batch), "g": 0})
                mlflow.log_metrics({
                    "avg_jct": round(res.avg_jct, 4),
                    "throughput": round(res.throughput, 4),
                    "avg_jce": round(res.avg_jce, 4),
                    "cpu_util": round(res.cpu_util, 4),
                    "ram_util": round(res.ram_util, 4),
                    "disk_util": round(res.disk_util, 4),
                    "overhead_sec": round(res.overhead_sec, 6),
                })
            print(f"[sim] eps={eps:<4} policy={policy:<6} avg_jct={res.avg_jct:7.3f}s thr={res.throughput:.4f} jce={res.avg_jce:.4f} ram={res.ram_util:.2f}")

        for g in g_values:
            res = simulate(batch, "djsf", g=g)
            with mlflow.start_run(run_name=f"djsf_g{g}_eps{eps}"):
                mlflow.log_params({"policy": "djsf", "eps": eps, "n_jobs": len(batch), "g": g})
                mlflow.log_metrics({
                    "avg_jct": round(res.avg_jct, 4),
                    "throughput": round(res.throughput, 4),
                    "avg_jce": round(res.avg_jce, 4),
                    "cpu_util": round(res.cpu_util, 4),
                    "ram_util": round(res.ram_util, 4),
                    "disk_util": round(res.disk_util, 4),
                    "overhead_sec": round(res.overhead_sec, 6),
                })
            print(f"[sim] eps={eps:<4} policy=djsf_g{g} avg_jct={res.avg_jct:7.3f}s thr={res.throughput:.4f} jce={res.avg_jce:.4f} ram={res.ram_util:.2f}")


def main():
    p = argparse.ArgumentParser(description="Run SJF vs Tetris vs DJSF simulation experiments")
    p.add_argument("--config", default=None)
    p.add_argument("--g-values", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--eps-values", type=float, nargs="+", default=[0.0, 0.01, 0.1, 0.2])
    p.add_argument("--min-batch", type=int, default=60)
    args = p.parse_args()
    cfg = load_config(args.config)
    run_experiments(cfg, g_values=args.g_values, eps_values=args.eps_values, min_batch=args.min_batch)


if __name__ == "__main__":
    main()
