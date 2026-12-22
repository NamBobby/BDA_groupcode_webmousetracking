"""Unsupervised K-Means clustering of mouse trajectories on PySpark MLlib + MLflow."""
import argparse
import json

import mlflow
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark
from src.features.window_features import FEATURE_COLS


def run_kmeans(cfg: dict, k_values: list[int]) -> dict:
    """Fit KMeans on train actions and evaluate silhouette + cluster-source breakdown on test."""
    spark = get_spark("cluster-kmeans", cfg)
    seed = int(cfg.get("seed", 42))

    df = spark.read.parquet(cfg["paths"]["action_features"]).cache()
    train_df = df.filter(F.col("split") == "train").cache()
    test_df = df.filter(F.col("split") == "test").cache()

    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features_raw", handleInvalid="keep")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)
    evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster", metricName="silhouette")

    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("mouse_kmeans_clustering")

    results = {}
    for k in k_values:
        km = KMeans(featuresCol="features", predictionCol="cluster", k=k, seed=seed)
        pipe = Pipeline(stages=[assembler, scaler, km])
        with mlflow.start_run(run_name=f"kmeans_k{k}"):
            mlflow.log_params({"k": k, "seed": seed, "n_features": len(FEATURE_COLS)})
            fitted = pipe.fit(train_df)
            preds = fitted.transform(test_df).cache()
            sil = round(float(evaluator.evaluate(preds)), 4)
            mlflow.log_metric("silhouette", sil)

            dist = (
                preds.groupBy("cluster", "source")
                .count()
                .orderBy("cluster", "source")
                .collect()
            )
            dist_list = [{"cluster": r["cluster"], "source": r["source"], "count": r["count"]} for r in dist]
            results[k] = {"silhouette": sil, "distribution": dist_list}
            print(f"[kmeans k={k}] silhouette={sil} dist={json.dumps(dist_list)}")
            preds.unpersist()

    train_df.unpersist()
    test_df.unpersist()
    df.unpersist()
    return results


def main():
    p = argparse.ArgumentParser(description="Run PySpark K-Means clustering on action_features")
    p.add_argument("--config", default=None)
    p.add_argument("--k-values", type=int, nargs="+", default=[2, 3, 4])
    args = p.parse_args()

    cfg = load_config(args.config)
    run_kmeans(cfg, args.k_values)


if __name__ == "__main__":
    main()
