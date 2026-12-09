import csv
import json

import numpy as np
import polars as pl
import pytest

from avito_recs.data import DAY_US, HOUR_US, TIME, future_messages
from avito_recs.model import Recommender, fit_index
from avito_recs.pipeline import build_dataset, evaluate, predict
from avito_recs.validate import validate_answer


@pytest.fixture()
def fixture_data(tmp_path):
    catalog = pl.DataFrame({
        "item_id": [-10, 11, 12, 13, 14, 20, 30],
        "microcat_id": [1, 1, 1, 1, 1, 2, 1],
        "region_id": [1, 1, 1, 1, 1, 1, 2],
        "location_id": [4, 4, 5, 4, 4, 4, 4],
    })
    catalog.write_parquet(tmp_path / "catalog.parquet")
    events = [
        (1, -10, "view", -HOUR_US), (1, 11, "favorite", -2 * HOUR_US),
        (1, 13, "first_text_message", -20 * DAY_US),
        (2, -10, "view", -3 * HOUR_US), (2, 12, "view", -HOUR_US),
        (3, -10, "view", -HOUR_US), (3, 12, "favorite", -HOUR_US),
        (1, 20, "view", -HOUR_US), (1, 30, "view", -HOUR_US),
        (1, 11, "first_text_message", HOUR_US),
        (1, 14, "first_text_message", HOUR_US),
        (2, 14, "favorite", 0),  # Правая граница не входит в признаки.
    ]
    h = pl.DataFrame(events, schema=["user_id", "item_id", "event_type", TIME], orient="row")
    h.join(catalog, on="item_id").write_parquet(tmp_path / "history.parquet")
    queries = pl.DataFrame({"request_id": ["r1", "r2"], "user_id": [1, 999],
                            "anchor_item_id": [-10, 999], "anchor_view_offset_us": [-HOUR_US] * 2})
    queries.write_parquet(tmp_path / "requests.parquet")
    directory = tmp_path / "model"
    fit_index(tmp_path / "catalog.parquet", tmp_path / "history.parquet", directory, 0)
    (directory / "ranking.json").write_text(json.dumps({"mode": "baseline"}))
    return tmp_path, directory, queries


def test_temporal_features_and_eligibility(fixture_data):
    path, directory, _ = fixture_data
    model = Recommender(directory)
    ids, features = model.candidates(1, -10, -HOUR_US)
    assert set(model.item_id[ids]) == {11, 12, 14}
    assert 13 in model.contacted(1)  # Старше 7 дней: всё равно исключаем.
    assert model.stats[model.item_index(14)].sum() == 0
    assert model.stats[model.item_index(11), 2] == 0  # Будущее сообщение скрыто.
    assert features.shape == (3, 15)
    assert len(model.candidates(999, 999, -HOUR_US)[0]) == 0
    with pytest.raises(ValueError, match="cutoff"):
        model.candidates(1, -10, 0)


def test_metrics_use_all_relevant_items_not_just_retrieved():
    dataset = {"sizes": np.array([2, 1]), "relevant": np.array([3, 0]),
               "y": np.array([0, 1, 0])}
    metrics = evaluate(dataset, np.array([2., 1., 3.]))
    expected = (1 / np.log2(3)) / sum(1 / np.log2(np.arange(2, 5)))
    assert metrics["ndcg_at_10_positive"] == pytest.approx(expected)
    assert metrics["ndcg_at_10_all"] == pytest.approx(expected / 2)
    assert metrics["recall_at_100_positive"] == pytest.approx(1 / 3)


def test_end_to_end_csv_and_independent_validator(fixture_data):
    path, directory, _ = fixture_data
    answer = path / "answer.csv"
    report = predict(directory, path / "requests.parquet", answer, batch_size=1)
    assert report["rows"] == 2
    assert report["unknown_anchors"] == 1
    checked = validate_answer(answer, path / "requests.parquet", path / "catalog.parquet",
                              path / "history.parquet")
    assert checked["recommendations"] == 3
    with answer.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerows([["request_id", "item_ids"], ["r1", "13"], ["r2", ""]])
    with pytest.raises(ValueError, match="already contacted"):
        validate_answer(answer, path / "requests.parquet", path / "catalog.parquet",
                        path / "history.parquet")


def test_labels_cannot_change_candidates(fixture_data):
    path, directory, queries = fixture_data
    model = Recommender(directory)
    a = build_dataset(model, queries, future_messages(path / "history.parquet", 0), path / "a.npz")
    b = build_dataset(model, queries, pl.DataFrame({"user_id": [], "item_id": []}), path / "b.npz")
    np.testing.assert_equal(a["x"], b["x"])
    assert a["y"].sum() == 2
    assert b["y"].sum() == 0
    assert a["relevant"].tolist() == [2, 0]


def test_no_same_group_neighbors_and_int32_lookup(fixture_data):
    _, directory, _ = fixture_data
    model = Recommender(directory)
    anchor = model.item_index(-10)
    model.microcat_id = model.microcat_id.copy()
    model.microcat_id[anchor] = 999
    ids, scores = model.neighbors(anchor)
    assert len(ids) == len(scores) == 0
    assert model._row(np.array([-5, 2, 9], dtype=np.int32), 2) == 1
    assert model._row(np.array([-5, 2, 9], dtype=np.int32), 2**40) is None


@pytest.mark.parametrize("bad_items", ["-10", "20", "30", "99999", "11 11"])
def test_validator_rejects_invalid_recommendations(fixture_data, bad_items):
    path, _, _ = fixture_data
    answer = path / "bad.csv"
    answer.write_text(f"request_id,item_ids\nr1,{bad_items}\nr2,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_answer(answer, path / "requests.parquet", path / "catalog.parquet",
                        path / "history.parquet")


def test_missing_region_never_recommended(fixture_data):
    path, _, _ = fixture_data
    catalog_path = path / "catalog.parquet"
    catalog = pl.read_parquet(catalog_path).with_columns(
        pl.when(pl.col("item_id") == 12).then(None).otherwise(pl.col("region_id")).alias("region_id")
    )
    catalog.write_parquet(catalog_path)
    fit_index(catalog_path, path / "history.parquet", path / "missing", 0)
    model = Recommender(path / "missing")
    assert model.item_index(12) is None
    assert model.manifest["excluded_missing_group"] == 1
