import json

import pytest
from pyspark.sql import SparkSession

from src.features import FEATURES, build_features, read_file, split
from src.generate import generate, to_file


@pytest.fixture(scope="session")
def spark():
    s = SparkSession.builder.master("local[1]").appName("tests").getOrCreate()
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def test_generator_is_deterministic():
    a = list(generate(50, seed=7))
    b = list(generate(50, seed=7))
    assert a == b


def test_generator_label_matches_delivery_time():
    for e in generate(500):
        # Label uses the unrounded hours, so allow a tiny rounding margin at 24h.
        if abs(e["delivery_hours"] - 24) > 0.01:
            assert e["late"] == int(e["delivery_hours"] > 24)


def test_generator_has_both_classes():
    labels = {e["late"] for e in generate(1000)}
    assert labels == {0, 1}


def test_features_have_expected_columns(spark, tmp_path):
    path = tmp_path / "events.jsonl"
    to_file(generate(300), path)
    out = build_features(read_file(spark, str(path)))
    assert out.columns == ["specimen_id", *FEATURES, "late"]
    assert out.count() == 300


def test_delivery_hours_is_not_a_feature():
    assert "delivery_hours" not in FEATURES


def test_duplicates_and_bad_rows_are_dropped(spark, tmp_path):
    events = list(generate(10))
    rows = events + [events[0]] + [{"specimen_id": None, "facility_id": "F001", "late": 1}]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    out = build_features(read_file(spark, str(path)))
    assert out.count() == 10


def test_weekend_and_cutoff_flags(spark, tmp_path):
    base = next(generate(1))
    saturday_evening = dict(base, specimen_id="A", collected_at="2026-03-07T17:30")
    tuesday_morning = dict(base, specimen_id="B", collected_at="2026-03-03T09:00")
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [saturday_evening, tuesday_morning]))
    rows = {r["specimen_id"]: r for r in build_features(read_file(spark, str(path))).collect()}
    assert (rows["A"]["is_weekend"], rows["A"]["after_cutoff"]) == (1, 1)
    assert (rows["B"]["is_weekend"], rows["B"]["after_cutoff"]) == (0, 0)


def test_split_is_disjoint_and_complete(spark, tmp_path):
    path = tmp_path / "events.jsonl"
    to_file(generate(1000), path)
    df = build_features(read_file(spark, str(path)))
    train, test = split(df)
    train_ids = {r[0] for r in train.select("specimen_id").collect()}
    test_ids = {r[0] for r in test.select("specimen_id").collect()}
    assert not train_ids & test_ids
    assert len(train_ids) + len(test_ids) == 1000
    assert 100 < len(test_ids) < 300
