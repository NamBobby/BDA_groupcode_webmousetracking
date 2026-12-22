"""Flask Web Demo: capture browser mouse logs, run PySpark batch inference, render Heatmap."""
import csv
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark
from src.etl.ingest_web import ingest_web_csv
from src.features.window_features import extract_action_features

app = Flask(__name__)
_STATE = {"cfg": None, "spark": None, "model": None}


def _get_runtime():
    if _STATE["cfg"] is None:
        _STATE["cfg"] = load_config()
    if _STATE["spark"] is None:
        _STATE["spark"] = get_spark("web-demo", _STATE["cfg"])
    if _STATE["model"] is None:
        model_dir = PROJECT_ROOT / "models" / "best_classifier"
        _STATE["model"] = PipelineModel.load(str(model_dir))
    return _STATE["cfg"], _STATE["spark"], _STATE["model"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(silent=True) or {}
    events = payload.get("events", [])
    if len(events) < 10:
        return jsonify({"error": "Cần ít nhất 10 sự kiện chuột (hãy di chuột và click/thả ít nhất 1 lần)."}), 400

    cfg, spark, model = _get_runtime()
    session_id = f"web_{uuid.uuid4().hex[:8]}"
    web_dir = Path(cfg["paths"]["raw_web_logs"])
    web_dir.mkdir(parents=True, exist_ok=True)
    csv_path = web_dir / f"{session_id}.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ts_ms", "button", "state", "x", "y", "viewport_w", "viewport_h"])
        for ev in events:
            writer.writerow([
                int(ev.get("ts_ms", 0)),
                ev.get("button", "NoButton"),
                ev.get("state", "Move"),
                int(ev.get("x", 0)),
                int(ev.get("y", 0)),
                int(ev.get("viewport_w", 800)),
                int(ev.get("viewport_h", 400)),
            ])

    df = ingest_web_csv(spark, str(csv_path), session_id, cfg).cache()
    total_events = df.count()

    # Heatmap 50x50 on Spark
    bins = 50
    hm_rows = (
        df.withColumn("bin_x", F.least(F.lit(bins - 1), F.greatest(F.lit(0), F.floor(F.col("x_norm") * bins).cast("int"))))
        .withColumn("bin_y", F.least(F.lit(bins - 1), F.greatest(F.lit(0), F.floor(F.col("y_norm") * bins).cast("int"))))
        .groupBy("bin_x", "bin_y")
        .agg(F.count("*").alias("count"))
        .collect()
    )
    heatmap_cells = [{"x": int(r["bin_x"]), "y": int(r["bin_y"]), "count": int(r["count"])} for r in hm_rows]

    # Action features + PySpark MLlib inference
    feat_df = extract_action_features(df, min_len=10, max_len=128, allowed_labels=(-1,))
    n_actions = feat_df.count()
    actions_out = []
    human_cnt = bot_cnt = 0
    avg_bot_prob = 0.0

    if n_actions > 0:
        preds = model.transform(feat_df).select("action_id", "n_points", "dur_ms", "straightness", "prediction", "probability").collect()
        probs = []
        for r in preds:
            p_bot = float(r["probability"][1])
            pred = int(r["prediction"])
            if pred == 1:
                bot_cnt += 1
            else:
                human_cnt += 1
            probs.append(p_bot)
            actions_out.append({
                "action_id": int(r["action_id"]),
                "n_points": int(r["n_points"]),
                "dur_ms": int(r["dur_ms"]),
                "straightness": round(float(r["straightness"]), 3),
                "prediction": "Bot" if pred == 1 else "Human",
                "bot_prob": round(p_bot, 3),
            })
        avg_bot_prob = round(sum(probs) / len(probs), 4)

    df.unpersist()

    if n_actions == 0:
        verdict = "Chưa đủ action hoàn chỉnh (hãy nhấn và thả chuột để kết thúc ít nhất 1 nét >= 10 điểm)"
    elif bot_cnt > human_cnt:
        verdict = f"BOT (xác suất TB {avg_bot_prob * 100:.1f}%)"
    else:
        verdict = f"HUMAN (xác suất Bot TB {avg_bot_prob * 100:.1f}%)"

    return jsonify({
        "session_id": session_id,
        "csv_file": str(csv_path),
        "total_events": total_events,
        "num_actions": n_actions,
        "human_actions": human_cnt,
        "bot_actions": bot_cnt,
        "avg_bot_prob": avg_bot_prob,
        "verdict": verdict,
        "heatmap_cells": heatmap_cells,
        "actions": actions_out,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False)
