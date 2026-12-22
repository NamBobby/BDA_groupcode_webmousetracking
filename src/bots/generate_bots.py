"""Generate SapiAgent-style bot trajectories (bot_bezier & bot_humancurve) headlessly."""
import argparse
import os
import random
import sys
import types
from typing import List, Tuple

import numpy as np
from pyspark.sql import DataFrame, Window, functions as F

# Prevent pyautogui/X11 DISPLAY errors on headless Ubuntu VMs
if "pyautogui" not in sys.modules:
    sys.modules["pyautogui"] = types.ModuleType("pyautogui")

from pyclick import HumanCurve  # noqa: E402
from pyclick._beziercurve import BezierCurve  # noqa: E402

from src.common.config import load_config
from src.common.schemas import MOUSE_EVENTS_SCHEMA, validate_mouse_events
from src.common.spark_session import get_spark


def _clip_int_coord(val: float) -> int:
    return max(0, int(round(val)))


def _clip_norm(val: float) -> float:
    return float(min(1.0, max(0.0, val)))


def _generate_points(
    bot_type: str,
    start: Tuple[int, int],
    end: Tuple[int, int],
    n_points: int,
    rng: random.Random,
) -> List[Tuple[float, float]]:
    """Generate n_points (x, y) using BezierCurve or HumanCurve."""
    if start == end:
        return [(float(start[0]), float(start[1]))] * n_points

    if bot_type == "bot_bezier":
        minx, maxx = min(start[0], end[0]), max(start[0], end[0])
        miny, maxy = min(start[1], end[1]), max(start[1], end[1])
        ctrl = (rng.randint(minx, maxx), rng.randint(miny, maxy))
        pts = BezierCurve.curvePoints(n_points, [start, ctrl, end])
    else:
        hc = HumanCurve(start, end)
        pts = hc.generateCurve(targetPoints=n_points)

    # Ensure exact length n_points
    if len(pts) > n_points:
        pts = pts[:n_points]
    elif len(pts) < n_points:
        pts = list(pts) + [pts[-1]] * (n_points - len(pts))
    return [(float(p[0]), float(p[1])) for p in pts]


def generate_bots(cfg: dict, curated_dir: str | None = None, validate: bool = True) -> DataFrame:
    """Read human sapimouse actions, generate 50/50 bezier/humancurve bots, and write Parquet."""
    spark = get_spark("generate-bots", cfg)
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

    out_dir = curated_dir or cfg["paths"]["curated_mouse_events"]
    etl_cfg = cfg["etl"]
    min_len = int(etl_cfg.get("min_action_len", 10))
    max_len = int(etl_cfg.get("max_action_len", 128))
    bezier_ratio = float(cfg.get("bots", {}).get("bezier_ratio", 0.5))
    seed = int(cfg.get("seed", 42))

    human = spark.read.parquet(out_dir).filter(F.col("source") == "sapimouse")

    # 1. Empirical dt distribution from TRAIN human actions only (Decision D7 & D8)
    w_act = Window.partitionBy("session_id", "action_id").orderBy("ts_ms", "seq")
    train_dts = (
        human.filter((F.col("split") == "train") & F.col("action_id").isNotNull())
        .withColumn("dt", F.col("ts_ms") - F.lag("ts_ms", 1).over(w_act))
        .filter(F.col("dt") > 0)
        .select("dt")
        .limit(100000)
        .collect()
    )
    dt_pool = np.array([max(1, int(r["dt"])) for r in train_dts], dtype=np.int64)
    if len(dt_pool) == 0:
        dt_pool = np.array([8, 12, 16, 20], dtype=np.int64)

    # 2. Extract action start/stop & session bounds
    w_ses = Window.partitionBy("session_id")
    human_bounds = (
        human.withColumn("s_min_x", F.min("x").over(w_ses))
        .withColumn("s_max_x", F.max("x").over(w_ses))
        .withColumn("s_min_y", F.min("y").over(w_ses))
        .withColumn("s_max_y", F.max("y").over(w_ses))
        .filter(F.col("action_id").isNotNull())
    )

    actions_df = (
        human_bounds.groupBy("user_id", "session_id", "session_type", "sub_session_id", "action_id", "split")
        .agg(
            F.first("x").alias("start_x"),
            F.first("y").alias("start_y"),
            F.last("x").alias("end_x"),
            F.last("y").alias("end_y"),
            F.count("*").alias("n_points"),
            (F.max("ts_ms") - F.min("ts_ms")).alias("dur_ms"),
            F.first("s_min_x").alias("s_min_x"),
            F.first("s_max_x").alias("s_max_x"),
            F.first("s_min_y").alias("s_min_y"),
            F.first("s_max_y").alias("s_max_y"),
        )
        .filter((F.col("n_points") >= min_len) & (F.col("n_points") <= max_len))
    )

    # Collect compact action summaries (~21K max) and generate trajectories
    actions = actions_df.orderBy("session_id", "action_id").collect()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    ingest_ver = cfg.get("ingest_version", "v1.0")

    rows = []
    session_offsets = {}
    for row in actions:
        bot_type = "bot_bezier" if rng.random() < bezier_ratio else "bot_humancurve"
        n_pts = int(row["n_points"])
        pts = _generate_points(
            bot_type,
            (int(row["start_x"]), int(row["start_y"])),
            (int(row["end_x"]), int(row["end_y"])),
            n_pts,
            rng,
        )

        bot_session = f"bot_{row['session_id']}"
        base_ts, seq_base = session_offsets.get(bot_session, (0, 0))

        if bot_type == "bot_bezier":
            dur = max(n_pts - 1, int(row["dur_ms"]))
            dts = np.full(n_pts - 1, max(1, int(round(dur / max(1, n_pts - 1)))), dtype=np.int64)
        else:
            dts = np_rng.choice(dt_pool, size=n_pts - 1, replace=True)

        ts_offsets = np.concatenate(([0], np.cumsum(dts)))
        s_min_x, s_max_x = int(row["s_min_x"]), int(row["s_max_x"])
        s_min_y, s_max_y = int(row["s_min_y"]), int(row["s_max_y"])
        dx_span = max(1, s_max_x - s_min_x)
        dy_span = max(1, s_max_y - s_min_y)

        for i, (px, py) in enumerate(pts):
            xi = _clip_int_coord(px)
            yi = _clip_int_coord(py)
            xn = _clip_norm((xi - s_min_x) / dx_span)
            yn = _clip_norm((yi - s_min_y) / dy_span)
            state = "Released" if i == n_pts - 1 else "Move"
            rows.append((
                bot_type,
                row["user_id"],
                bot_session,
                row["session_type"],
                int(row["sub_session_id"]),
                int(row["action_id"]),
                seq_base + i,
                int(base_ts + ts_offsets[i]),
                xi,
                yi,
                xn,
                yn,
                None,
                None,
                "NoButton",
                state,
                1,
                row["split"],
                ingest_ver,
            ))

        session_offsets[bot_session] = (int(base_ts + ts_offsets[-1] + 50), seq_base + n_pts)

    bot_df = spark.createDataFrame(rows, schema=MOUSE_EVENTS_SCHEMA)
    bot_df.write.mode("overwrite").partitionBy("source").parquet(out_dir)
    print(f"[generate_bots] wrote {len(rows)} bot events ({len(actions)} actions) to {out_dir}")

    full_df = spark.read.parquet(out_dir)
    if validate:
        stats = validate_mouse_events(full_df, check_balance=True)
        print(f"[generate_bots] full curated validated: {stats}")
    return full_df


def main():
    p = argparse.ArgumentParser(description="Generate SapiAgent bots into curated mouse_events")
    p.add_argument("--config", default=None)
    p.add_argument("--curated-dir", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    generate_bots(cfg, curated_dir=args.curated_dir, validate=True)


if __name__ == "__main__":
    main()
