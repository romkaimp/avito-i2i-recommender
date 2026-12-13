import csv
import json

import numpy as np
import polars as pl
import pytest

from avito_recs.data import DAY_US, HOUR_US, TIME
from avito_recs.examples import batches
from avito_recs.inference import predict
from avito_recs.neighbors import find_neighbors
from avito_recs.retrieval import FEATURES
from avito_recs.store import Store, prepare
from avito_recs.timeline import Timeline
from avito_recs.transfer import NAMES, Transfer
from avito_recs.validate import validate_answer
from avito_recs.windows import labeled_queries, metrics


@pytest.fixture
def sample(tmp_path):
    catalog = pl.DataFrame({
        "item_id": [-10, 11, 12, 13, 14, 20, 30, 40],
        "microcat_id": [1, 1, 1, 1, 1, 2, 1, 1],
        "region_id": [1, 1, 1, 1, 1, 1, 2, None],
        "location_id": [4, 4, 5, 4, 4, 4, 4, 4],
    })
    catalog.write_parquet(tmp_path / "catalog.parquet")
    events = [
        (1, -10, "view", -HOUR_US), (1, 11, "view", -3 * HOUR_US),
        (1, 11, "favorite", -2 * HOUR_US), (1, 13, "first_text_message", -20 * DAY_US),
        (2, -10, "view", -3 * HOUR_US), (2, 12, "view", -HOUR_US),
        (3, -10, "view", -HOUR_US), (3, 12, "favorite", -HOUR_US),
        (1, 20, "view", -HOUR_US), (1, 30, "view", -HOUR_US),
        (1, 11, "first_text_message", 0), (1, 14, "first_text_message", HOUR_US),
        (2, 14, "favorite", 0), (1, -10, "first_text_message", HOUR_US),
        (1, 12, "first_text_message", DAY_US),
    ]
    h = pl.DataFrame(events, schema=["user_id", "item_id", "event_type", TIME], orient="row")
    h.join(catalog, on="item_id").write_parquet(tmp_path / "history.parquet")
    requests = pl.DataFrame({"request_id": ["r1", "r2", "r3"], "user_id": [1, 999, 999],
                             "anchor_item_id": [-10, 999, -10],
                             "anchor_view_offset_us": [-HOUR_US] * 3})
    requests.write_parquet(tmp_path / "requests.parquet")
    prepare(tmp_path, tmp_path / "index", DAY_US)
    return tmp_path, requests


def test_past_only_and_eligibility(sample):
    path, requests = sample
    store = Store(path / "index")
    rows = {q: result for qs, data in batches(store, requests, 0)
            for q, result in zip(qs, data)}
    ids, x = rows[0]
    assert set(ids) == {11, 12, 14}  # Контакт двадцатидневной давности исключён.
    assert x[ids == 14, FEATURES.index("audience")].item() == 0
    assert x[ids == 11, FEATURES.index("messages")].item() == 0
    assert x[ids == 11, FEATURES.index("my_favorites")].item() == 1
    assert x[ids == 12, FEATURES.index("anchor_overlap")].item() > 0
    assert 1 not in rows  # Неизвестный anchor.
    assert set(rows[2][0]) == {11, 12, 13, 14}  # Новый пользователь.
    with pytest.raises(ValueError, match="Anchor"):
        list(batches(store, requests, -HOUR_US))


def test_last_view_and_label_boundaries(sample):
    path, _ = sample
    queries, total = labeled_queries(path, 0)
    assert total == 5  # Три группы пользователя 1 и ещё два покупателя.
    assert queries.select("user_id", "anchor_item_id", "targets").rows() == [(1, -10, [11, 14])]


def test_no_future_leakage(sample):
    path, requests = sample
    prepare(path, path / "past", 0)
    before = list(batches(Store(path / "past"), requests, 0))
    after = list(batches(Store(path / "index"), requests, 0))
    for (_, a), (_, b) in zip(before, after, strict=True):
        for (ids_a, x_a), (ids_b, x_b) in zip(a, b, strict=True):
            np.testing.assert_array_equal(ids_a, ids_b)
            np.testing.assert_array_equal(x_a, x_b)


def test_metrics_count_missed_targets_and_empty_results():
    values, _ = metrics(np.array([0, 1]), np.array([2., 1.]), [2, 0], [3, 1], 4)
    dcg = 1 / np.log2(3)
    expected = dcg / sum(1 / np.log2(np.arange(2, 5)))
    assert values["ndcg10"] == pytest.approx(expected / 2)
    assert values["ndcg10_all"] == pytest.approx(expected / 4)
    assert values["recall100"] == pytest.approx(1 / 6)


def test_cross_market_neighbor_and_unavailable_events(tmp_path):
    # Сосед видел ту же карточку в другом регионе. Его действия в текущей
    # группе полезны, но запрещённые и снятые карточки не могут попасть в ответ.
    catalog = pl.DataFrame({"item_id": [10, 11, 12, 20], "microcat_id": [1]*4,
                            "region_id": [1, 1, 1, 2], "location_id": [1, 1, 1, 2]})
    catalog.write_parquet(tmp_path / "catalog.parquet")
    events = [(1, 10, -30), (1, 20, -60), (2, 20, -50), (2, 11, -40),
              (3, 12, -20), (3, 20, 0), (1, 99, -120)]
    pl.DataFrame(events, schema=["user_id", "item_id", TIME], orient="row").with_columns(
        pl.lit("view").alias("event_type")
    ).write_parquet(tmp_path / "history.parquet")
    folder = tmp_path / "index"
    prepare(tmp_path, folder, 10)
    _, indices, sim = find_neighbors(folder, np.array([1]), 0)
    buyers = Timeline(folder).buyers
    assert buyers[indices[0, sim[0] > 0]].tolist() == [2]
    q = pl.DataFrame({"user_id": [1], "anchor_item_id": [10], "anchor_view_offset_us": [-30]})
    ids, x = next(batches(Store(folder), q, 0))[1][0]
    assert set(ids) == {11, 12}
    assert x[ids == 11, FEATURES.index("cross_view")].item() > 0
    assert x[ids == 12, FEATURES.index("cross_view")].item() == 0


def test_feature_schema_is_unique():
    assert len(FEATURES) == len(set(FEATURES))


def test_no_transfer_from_future_and_graph_reuse(sample):
    path, _ = sample
    folder = path / "index"
    graph = Transfer(folder, 0)
    graph.save(path / "graph")
    loaded = Transfer(folder, 0, path / "graph")
    buyers = np.array([1, 2, 999])
    ids = np.array([12, 14, 11, 14, 11])
    sizes = np.array([2, 2, 1])
    x = graph.describe(buyers, ids, sizes)
    assert x[0, NAMES.index("path_sum")] > 0
    assert x[1, NAMES.index("path_sum")] == 0
    assert x[1, NAMES.index("city_mass")] > 0
    assert not x[-1].any()
    np.testing.assert_array_equal(x, loaded.describe(buyers, ids, sizes))
    with pytest.raises(ValueError, match="cutoff"):
        Transfer(folder, -1, path / "graph")


def test_transfer_uses_an_indirect_connection_without_a_shared_view(tmp_path):
    # Покупатели 1 и 3 не видели одинаковых карточек, но 2 видел обе.
    catalog = pl.DataFrame({"item_id": [11, 12, 13, 14], "microcat_id": [1, 2, 1, 1],
                            "region_id": [1]*4, "location_id": [7, 8, 8, 8]})
    catalog.write_parquet(tmp_path / "catalog.parquet")
    events = [(1, 11, -50), (2, 11, -40), (2, 12, -30), (3, 12, -20), (3, 13, -10)]
    pl.DataFrame(events, schema=["user_id", "item_id", TIME], orient="row").with_columns(
        pl.lit("view").alias("event_type")
    ).write_parquet(tmp_path / "history.parquet")
    prepare(tmp_path, tmp_path / "index")
    graph = Transfer(tmp_path / "index", 0)
    x = graph.describe(np.array([1]), np.array([13, 14]), np.array([2]))
    assert x[0, NAMES.index("path_sum")] == 0
    assert x[0, NAMES.index("via_community")] > 0
    assert x[1, NAMES.index("via_community")] == 0


def test_recall_and_oracle_with_over_100_candidates():
    y = np.zeros(120, dtype=np.uint8)
    y[-1] = 1
    raw, _ = metrics(y, -np.arange(len(y)), [120], [1], 1)
    best, _ = metrics(y, y, [120], [1], 1)
    assert raw["recall100"] == 0
    assert best["ndcg10"] == best["recall100"] == 1


def test_attention_is_independent_of_padding_and_order():
    import torch

    from avito_recs.neural import RankingNet, loss
    torch.manual_seed(2)
    x = torch.randn(2, 5, len(FEATURES))
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    net = RankingNet().eval()
    y = torch.zeros(2, 5, 2)
    y[0, 0] = 1
    original = net(x, mask)
    x = x.clone()
    x[~mask] = -50
    assert torch.allclose(net(x, mask)[mask], original[mask], atol=1e-6)
    order = [2, 0, 4, 3, 1]
    permuted = net(x[:, order], mask[:, order])
    assert torch.allclose(original[:, order][mask[:, order]], permuted[mask[:, order]], atol=1e-6)
    error = loss(original, mask, y)
    assert torch.isfinite(error)
    error.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_supervision_is_not_a_feature(sample):
    from avito_recs.examples import make_fold
    from avito_recs.neural import read_day
    path, _ = sample
    make_fold(path, path, day=1, cutoff=DAY_US)
    (x, mask, y), _ = read_day(path, 1, "cpu", None)
    assert x.shape[-1] == len(FEATURES)
    assert mask.sum().item() == 3
    assert y[:, :, 0].sum().item() == 2
    assert (y[:, :, 0] <= y[:, :, 1]).all()


def test_predict_roundtrip(sample):
    import torch

    from avito_recs.neural import SETTINGS, RankingNet, fit_scale

    path, _ = sample
    serving = path / "serving"
    prepare(path, serving / "index", 0)
    Transfer(serving / "index", 0).save(serving / "graph")
    x = np.random.default_rng(0).normal(size=(50, len(FEATURES))).astype(np.float32)
    for name, attention, seed, _ in SETTINGS:
        torch.manual_seed(seed)
        model = RankingNet(attention)
        torch.save({"attention": attention, "weights": model.state_dict(),
                    "stats": fit_scale(x, "cpu")}, serving / f"{name}.pt")
    (serving / "ranking.json").write_text(json.dumps({"selected": "neural", "transfer": True}))
    answer = path / "answer.csv"
    predict(serving, path / "requests.parquet", answer, batch_size=1)
    checked = validate_answer(answer, path / "requests.parquet", path / "catalog.parquet",
                              path / "history.parquet")
    assert checked["recommendations"] == 7
    with answer.open(encoding="utf-8", newline="") as f:
        assert list(csv.reader(f))[2] == ["r2", ""]


@pytest.mark.parametrize("bad_items", ["-10", "13", "20", "30", "40", "99999", "11 11"])
def test_validator_rejects_invalid_recommendations(sample, bad_items):
    path, _ = sample
    answer = path / "bad.csv"
    answer.write_text(f"request_id,item_ids\nr1,{bad_items}\nr2,\nr3,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_answer(answer, path / "requests.parquet", path / "catalog.parquet",
                        path / "history.parquet")
