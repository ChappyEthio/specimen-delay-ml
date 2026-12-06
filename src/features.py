"""Spark job: turn raw specimen events into model features.

Read from Kafka:  python -m src.features --kafka localhost:9092 --out data/features
Read from a file: python -m src.features --input data/events.jsonl --out data/features

Writes Parquet to <out>/train and <out>/test (an 80/20 split by specimen id).
"""
import argparse

import pyspark
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

TOPIC = "specimen-events"
COURIERS = ["motorbike", "car", "public_transport"]
SAMPLE_TYPES = ["sputum", "blood", "urine", "swab"]

EVENT_SCHEMA = StructType(
    [
        StructField("specimen_id", StringType()),
        StructField("facility_id", StringType()),
        StructField("distance_km", DoubleType()),
        StructField("rural", IntegerType()),
        StructField("sample_type", StringType()),
        StructField("courier", StringType()),
        StructField("rain_mm", DoubleType()),
        StructField("backlog", IntegerType()),
        StructField("collected_at", StringType()),
        StructField("delivery_hours", DoubleType()),
        StructField("late", IntegerType()),
    ]
)

# Columns the model uses, in order. `delivery_hours` is left out on purpose:
# it is only known after delivery, so using it would leak the answer.
FEATURES = [
    "distance_km",
    "rural",
    "rain_mm",
    "backlog",
    "hour",
    "is_weekend",
    "after_cutoff",
    "facility_volume",
    "facility_avg_backlog",
] + [f"courier_{c}" for c in COURIERS] + [f"sample_{s}" for s in SAMPLE_TYPES]


def spark_session(with_kafka: bool) -> SparkSession:
    builder = SparkSession.builder.appName("specimen-features").master("local[*]")
    if with_kafka:
        # Downloads the Spark-Kafka connector that matches the installed Spark.
        scala = "2.13"
        pkg = f"org.apache.spark:spark-sql-kafka-0-10_{scala}:{pyspark.__version__}"
        builder = builder.config("spark.jars.packages", pkg)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_kafka(spark: SparkSession, bootstrap: str) -> DataFrame:
    raw = (
        spark.read.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "earliest")
        .load()
    )
    return raw.select(
        F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e")
    ).select("e.*")


def read_file(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.schema(EVENT_SCHEMA).json(path)


def build_features(events: DataFrame) -> DataFrame:
    ts = F.to_timestamp("collected_at")
    df = (
        events.dropna(subset=["specimen_id", "facility_id", "late"])
        .dropDuplicates(["specimen_id"])
        .withColumn("hour", F.hour(ts))
        # dayofweek: 1 = Sunday, 7 = Saturday
        .withColumn("is_weekend", F.dayofweek(ts).isin(1, 7).cast("int"))
        .withColumn("after_cutoff", (F.col("hour") >= 16).cast("int"))
    )

    by_facility = Window.partitionBy("facility_id")
    df = df.withColumn("facility_volume", F.count("*").over(by_facility)).withColumn(
        "facility_avg_backlog", F.avg("backlog").over(by_facility)
    )

    for c in COURIERS:
        df = df.withColumn(f"courier_{c}", (F.col("courier") == c).cast("int"))
    for s in SAMPLE_TYPES:
        df = df.withColumn(f"sample_{s}", (F.col("sample_type") == s).cast("int"))

    cols = [F.col(c).cast("double").alias(c) for c in FEATURES]
    return df.select("specimen_id", *cols, F.col("late").cast("int"))


def split(df: DataFrame, test_pct: int = 20):
    bucket = F.abs(F.xxhash64("specimen_id")) % 100
    return df.where(bucket >= test_pct), df.where(bucket < test_pct)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--kafka", help="Kafka bootstrap server, e.g. localhost:9092")
    source.add_argument("--input", help="JSON Lines file of events")
    p.add_argument("--out", default="data/features")
    args = p.parse_args()

    spark = spark_session(with_kafka=bool(args.kafka))
    events = read_kafka(spark, args.kafka) if args.kafka else read_file(spark, args.input)
    features = build_features(events)
    train, test = split(features)
    train.write.mode("overwrite").parquet(f"{args.out}/train")
    test.write.mode("overwrite").parquet(f"{args.out}/test")
    print(f"train rows: {train.count()}, test rows: {test.count()} -> {args.out}")
    spark.stop()


if __name__ == "__main__":
    main()
