import pytest

tf = pytest.importorskip("tensorflow")

from pyspark.sql import SparkSession  # noqa: E402

from src.features import build_features, read_file, split  # noqa: E402
from src.generate import generate, to_file  # noqa: E402
from src.train import train  # noqa: E402


def test_model_beats_baseline(tmp_path):
    spark = SparkSession.builder.master("local[1]").appName("train-test").getOrCreate()
    events = tmp_path / "events.jsonl"
    to_file(generate(4000), events)
    tr, te = split(build_features(read_file(spark, str(events))))
    tr.write.parquet(str(tmp_path / "f/train"))
    te.write.parquet(str(tmp_path / "f/test"))

    metrics = train(str(tmp_path / "f"), str(tmp_path / "m/model.keras"), epochs=8)

    assert metrics["auc"] > 0.85
    majority = max(metrics["late_rate_test"], 1 - metrics["late_rate_test"])
    assert metrics["accuracy"] > majority
    assert (tmp_path / "m/model.keras").exists()
