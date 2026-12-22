"""Train PySpark MLlib classifiers (RF & GBT), log to MLflow, and report per-bot-type metrics."""
import argparse
import json
from pathlib import Path

import mlflow
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, functions as F

from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark
from src.features.window_features import FEATURE_COLS

TIME_COLS = {"dur_ms", "dt_mean_ms", "dt_std_ms"}


def _eval_subset(preds: DataFrame, prefix: str = "") -> dict:
    """Compute F1, ROC-AUC, and Accuracy on a prediction DataFrame."""
    n = preds.count()
    if n == 0:
        return {}
    ev_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    ev_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    ev_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}f1": round(float(ev_f1.evaluate(preds)), 4),
        f"{p}roc_auc": round(float(ev_auc.evaluate(preds)), 4),
        f"{p}accuracy": round(float(ev_acc.evaluate(preds)), 4),
    }


def train_and_evaluate(cfg: dict, use_time_features: bool = True) -> dict:
    """Train RF and GBT on action_features, evaluate overall & per-bot-type, log to MLflow."""
    spark = get_spark("train-classifier", cfg)
    seed = int(cfg.get("seed", 42))
    feat_cols = FEATURE_COLS if use_time_features else [c for c in FEATURE_COLS if c not in TIME_COLS]

    df = spark.read.parquet(cfg["paths"]["action_features"]).cache()
    train_df = df.filter(F.col("split") == "train").cache()
    test_df = df.filter(F.col("split") == "test").cache()

    assembler = VectorAssembler(inputCols=feat_cols, outputCol="features_raw", handleInvalid="keep")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)

    models = {
        "random_forest": RandomForestClassifier(
            labelCol="label", featuresCol="features", numTrees=50, maxDepth=8, seed=seed
        ),
        "gbt": GBTClassifier(
            labelCol="label", featuresCol="features", maxIter=40, maxDepth=5, seed=seed
        ),
    }

    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("mouse_bot_detection")

    results = {}
    best_name, best_f1, best_model = None, -1.0, None

    for name, clf in models.items():
        pipe = Pipeline(stages=[assembler, scaler, clf])
        with mlflow.start_run(run_name=f"{name}_{'full' if use_time_features else 'notime'}"):
            mlflow.log_params({
                "model": name,
                "seed": seed,
                "use_time_features": use_time_features,
                "n_features": len(feat_cols),
                "train_actions": train_df.count(),
                "test_actions": test_df.count(),
            })

            fitted = pipe.fit(train_df)
            preds = fitted.transform(test_df).cache()

            metrics = {}
            metrics.update(_eval_subset(preds, "overall"))
            metrics.update(_eval_subset(preds.filter(F.col("source").isin("sapimouse", "bot_bezier")), "bezier"))
            metrics.update(_eval_subset(preds.filter(F.col("source").isin("sapimouse", "bot_humancurve")), "humancurve"))

            mlflow.log_metrics(metrics)
            results[name] = metrics
            print(f"[{name}] {json.dumps(metrics)}")

            if metrics.get("overall_f1", 0.0) > best_f1:
                best_f1 = metrics["overall_f1"]
                best_name = name
                best_model = fitted
            preds.unpersist()

    if best_model is not None:
        model_dir = str(PROJECT_ROOT / "models" / "best_classifier")
        Path(model_dir).parent.mkdir(parents=True, exist_ok=True)
        best_model.write().overwrite().save(model_dir)
        print(f"[train_classifier] saved best model ({best_name}, F1={best_f1}) -> {model_dir}")

    train_df.unpersist()
    test_df.unpersist()
    df.unpersist()
    return results


def main():
    p = argparse.ArgumentParser(description="Train RF & GBT classifiers with MLflow logging")
    p.add_argument("--config", default=None)
    p.add_argument("--no-time-features", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    train_and_evaluate(cfg, use_time_features=not args.no_time_features)


if __name__ == "__main__":
    main()
