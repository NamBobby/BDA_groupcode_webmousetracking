"""Phase-1 discovery: profile candidate mouse-dynamics datasets with PySpark.
Usage: python scripts/discovery_profile.py   (JAVA_HOME must point to JDK 8/11/17)
Writes docs/_notes/profile_<dataset>.json  -- every number in PHASE1_DISCOVERY.md comes from these files.
"""
import json, os, sys, threading, time
import psutil
from pyspark.sql import SparkSession, functions as F, Window

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = f"{ROOT}/data/candidates"
OUT = f"{ROOT}/docs/_notes"
CORES, DRIVER_MEM = 2, "2g"   # emulate a small VM

spark = (SparkSession.builder.master(f"local[{CORES}]").appName("phase1-discovery")
         .config("spark.driver.memory", DRIVER_MEM).config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.enabled", "false").config("spark.sql.session.timeZone", "UTC").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")


class PeakMem:
    """Samples RSS of this process tree (driver python + JVM) -> peak MB."""
    def __enter__(self):
        self.peak, self.stop = 0, False
        self.p = psutil.Process(os.getpid())
        def run():
            while not self.stop:
                try:
                    rss = sum(c.memory_info().rss for c in [self.p] + self.p.children(recursive=True))
                    self.peak = max(self.peak, rss)
                except Exception:
                    pass
                time.sleep(0.2)
        self.t = threading.Thread(target=run, daemon=True); self.t.start(); return self
    def __exit__(self, *a):
        self.stop = True; self.t.join()
        self.peak_mb = round(self.peak / 1e6, 1)


# ---------------------------------------------------------------- loaders -> unified schema
# unified: session_id, user_id, ts (seconds, double), x, y, state, button, split, label
def load_balabit():
    base = f"{CAND}/balabit"
    df = (spark.read.option("header", True).option("inferSchema", True)
          .csv([f"{base}/training_files/*/session_*", f"{base}/test_files/*/session_*"])
          .withColumn("path", F.input_file_name()))
    df = (df.withColumn("session_id", F.regexp_extract("path", r"(session_\d+)", 1))
            .withColumn("user_id", F.regexp_extract("path", r"/(user\d+)/", 1))
            .withColumn("split", F.when(F.col("path").contains("/training_files/"), "train").otherwise("test")))
    lab = (spark.read.option("header", True).csv(f"{base}/public_labels.csv")
           .withColumnRenamed("filename", "session_id").withColumn("label", F.col("is_illegal").cast("int")).drop("is_illegal"))
    df = df.join(lab, "session_id", "left")
    return df.select("session_id", "user_id", F.col("client timestamp").cast("double").alias("ts"),
                     F.col("x").cast("double").alias("x"), F.col("y").cast("double").alias("y"),
                     "state", "button", "split", "label")


def load_sapimouse():
    base = f"{CAND}/sapimouse_raw/sapimouse"
    df = (spark.read.option("header", True).csv(f"{base}/*/session_*.csv").withColumn("path", F.input_file_name()))
    df = (df.withColumn("user_id", F.regexp_extract("path", r"/(user\d+)/", 1))
            .withColumn("session_id", F.regexp_extract("path", r"/(user\d+/session_[^/]+)\.csv", 1))
            .withColumn("split", F.regexp_extract("path", r"_(\dmin)\.csv", 1)))
    return df.select("session_id", "user_id", (F.col("client timestamp").cast("double") / 1000).alias("ts"),
                     F.col("x").cast("double").alias("x"), F.col("y").cast("double").alias("y"),
                     "state", "button", "split", F.lit(None).cast("int").alias("label"))


def load_captcha():
    f = f"{CAND}/captchasolve30k/sample_test_100MB.jsonl"
    schema = ("index INT, gameType STRING, duration INT, physicsTickCount INT, touchscreen BOOLEAN, "
              "tickInputs ARRAY<STRUCT<x:DOUBLE,y:DOUBLE,isDown:BOOLEAN,sampleIndex:INT>>")
    raw = spark.read.schema(schema).json(f)
    ex = raw.select(F.col("index").cast("string").alias("session_id"), "gameType", "touchscreen",
                    F.posexplode("tickInputs").alias("tick", "t"))
    return ex.select("session_id", F.lit(None).cast("string").alias("user_id"),
                     (F.col("tick") / 240.0).alias("ts"), F.col("t.x").alias("x"), F.col("t.y").alias("y"),
                     F.when(F.col("t.isDown"), "Down").otherwise("Move").alias("state"),
                     F.col("gameType").alias("button"), F.when(F.col("touchscreen"), "touch").otherwise("mouse").alias("split"),
                     F.lit(None).cast("int").alias("label"))


def profile(name, loader):
    t0 = time.time(); res = {"dataset": name}
    with PeakMem() as pm:
        df = loader().cache()
        n = df.count(); res["rows"] = n
        res["load_count_sec"] = round(time.time() - t0, 2)
        res["columns"] = df.columns
        # --- data quality
        nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in ["session_id", "ts", "x", "y", "state"]]).first().asDict()
        res["nulls"] = nulls
        res["null_pct"] = {k: round(100 * (v or 0) / n, 4) for k, v in nulls.items()}
        res["duplicate_rows"] = n - df.dropDuplicates(["session_id", "ts", "x", "y", "state"]).count()
        st = df.agg(F.min("x"), F.max("x"), F.min("y"), F.max("y"), F.min("ts"), F.max("ts")).first()
        res["x_range"] = [st[0], st[1]]; res["y_range"] = [st[2], st[3]]; res["ts_range"] = [st[4], st[5]]
        res["neg_coords"] = df.filter((F.col("x") < 0) | (F.col("y") < 0)).count()
        res["state_dist"] = {r["state"]: r["count"] for r in df.groupBy("state").count().orderBy(F.desc("count")).limit(8).collect()}
        # --- sessions / skew
        ses = df.groupBy("session_id").agg(F.count("*").cast("double").alias("n"), (F.max("ts") - F.min("ts")).alias("dur")).cache()
        sq = ses.approxQuantile("n", [0.0, 0.5, 0.9, 0.99, 1.0], 0.001)
        res["sessions"] = ses.count()
        res["rows_per_session"] = dict(zip(["min", "p50", "p90", "p99", "max"], sq))
        m = ses.agg(F.mean("n").alias("m"), F.stddev("n").alias("s")).first()
        res["rows_per_session"]["mean"] = round(m["m"], 1); res["rows_per_session"]["cv"] = round(m["s"] / m["m"], 3)
        res["skew_max_over_median"] = round(sq[4] / max(sq[1], 1), 2)
        res["skew_p90_over_p50"] = round(sq[2] / max(sq[1], 1), 2)
        dq = ses.approxQuantile("dur", [0.0, 0.5, 1.0], 0.001); res["session_duration_sec_min_p50_max"] = dq
        res["users"] = df.filter(F.col("user_id").isNotNull() & (F.col("user_id") != "")).select("user_id").distinct().count()
        res["split_dist"] = {str(r["split"]): r["count"] for r in df.groupBy("split").count().collect()}
        lab = df.filter(F.col("label").isNotNull()).select("session_id", "label").distinct()
        res["labelled_sessions"] = lab.count()
        res["label_dist"] = {str(r["label"]): r["count"] for r in lab.groupBy("label").count().collect()}
        # --- non-monotonic timestamps (within session, raw order not guaranteed in Spark -> use monotonically_increasing_id per file order)
        w = Window.partitionBy("session_id").orderBy("ts")
        # --- feature job (the real workload): velocity/accel/turn angle with Window functions
        t1 = time.time()
        d = (df.withColumn("px", F.lag("x").over(w)).withColumn("py", F.lag("y").over(w)).withColumn("pt", F.lag("ts").over(w))
               .withColumn("dt", F.col("ts") - F.col("pt"))
               .withColumn("dist", F.sqrt((F.col("x") - F.col("px")) ** 2 + (F.col("y") - F.col("py")) ** 2))
               .withColumn("v", F.when(F.col("dt") > 0, F.col("dist") / F.col("dt")))
               .withColumn("pv", F.lag("v").over(w))
               .withColumn("a", F.when(F.col("dt") > 0, (F.col("v") - F.col("pv")) / F.col("dt")))
               .withColumn("ang", F.atan2(F.col("y") - F.col("py"), F.col("x") - F.col("px")))
               .withColumn("turn", F.abs(F.col("ang") - F.lag("ang").over(w))))
        feat = d.groupBy("session_id").agg(F.count("*").alias("n"), F.mean("v").alias("v_mean"), F.stddev("v").alias("v_std"),
                                           F.max("v").alias("v_max"), F.mean(F.abs("a")).alias("a_abs_mean"),
                                           F.mean("turn").alias("turn_mean"), F.sum("dist").alias("path_len"),
                                           F.sum((F.col("dt") <= 0).cast("int")).alias("zero_or_neg_dt"))
        fr = feat.agg(F.count("*").alias("sessions_feat"), F.sum("zero_or_neg_dt").alias("zero_dt_rows"),
                      F.sum((F.col("v_mean").isNull()).cast("int")).alias("null_feature_sessions"),
                      F.mean("v_mean").alias("v_mean_avg"), F.mean("v_max").alias("v_max_avg")).first().asDict()
        res["feature_job"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fr.items()}
        res["feature_job_sec"] = round(time.time() - t1, 2)
        res["feature_rows_per_sec"] = int(n / max(res["feature_job_sec"], 1e-6))
    res["total_sec"] = round(time.time() - t0, 2)
    res["peak_rss_mb_driver_plus_jvm"] = pm.peak_mb
    res["spark_cfg"] = {"master": f"local[{CORES}]", "driver_memory": DRIVER_MEM}
    json.dump(res, open(f"{OUT}/profile_{name}.json", "w"), indent=2, default=str)
    print(json.dumps(res, indent=1, default=str)[:3000]); sys.stdout.flush()
    df.unpersist(); ses.unpersist()


if __name__ == "__main__":
    which = sys.argv[1:] or ["balabit", "sapimouse", "captcha"]
    L = {"balabit": load_balabit, "sapimouse": load_sapimouse, "captcha": load_captcha}
    for k in which:
        profile(k, L[k])
