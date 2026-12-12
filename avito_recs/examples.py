"""Общий путь расчёта кандидатов для исторических срезов и инференса."""

from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from .data import DAY_US, HOUR_US
from .retrieval import FEATURES, Group
from .neighbors import Neighbors, find_neighbors
from .store import Store
from .windows import labeled_queries, metrics


def batches(store, queries, cutoff, batch_size=512, neighbors=None):
    """Возвращает исходные номера запросов, ID кандидатов и признаки."""
    if cutoff > store.snapshot["cutoff"]:
        raise ValueError("Index ends before the requested cutoff")
    if (queries["anchor_view_offset_us"] >= cutoff).any():
        raise ValueError("Anchor outside the past window")
    if neighbors is None:
        arrays = find_neighbors(store.folder, queries["user_id"].to_numpy(), cutoff)
        neighbors = Neighbors(store.folder, arrays)
    keys = queries.select("user_id", "anchor_item_id", "anchor_view_offset_us").with_row_index("q")
    joined = keys.join(store.catalog.select("item_id", "group", "item"),
                       left_on="anchor_item_id", right_on="item_id").sort("group", "q")
    cat = store.catalog
    starts = np.r_[0, np.bincount(cat["group"].to_numpy()).cumsum()]
    item_id = cat["item_id"].to_numpy()
    location = cat["location_id"].to_numpy()
    for frame in joined.partition_by("group", maintain_order=True):
        g = frame["group"][0]
        part = slice(*starts[g:g + 2])
        events = store.past(g, cutoff)
        if not len(events[0]):
            # Нет наблюдений даже по anchor. Используем допустимые объявления
            # с приоритетом той же локации, затем меньшего ID.
            for q, a in frame.select("q", "item").iter_rows():
                ids, loc = item_id[part], location[part]
                order = np.argsort(loc != loc[a], kind="stable")
                chosen = ids[order[order != a][:100]]
                yield [q], [(chosen, np.zeros((len(chosen), len(FEATURES)), np.float32))]
            continue
        model = Group(item_id[part], location[part], events)
        for block in frame.iter_slices(batch_size):
            hours = (cutoff - block["anchor_view_offset_us"].to_numpy()) / HOUR_US
            rows = model.batch(block["user_id"].to_numpy(), block["item"].to_numpy(),
                               hours, neighbors, cutoff)
            yield block["q"].to_list(), list(rows)
        del model


def make_fold(data: Path, output: Path, day: int, cutoff: int = 0, neighbors=None):
    start = perf_counter()
    store = Store(output / "index")
    boundary = cutoff - day * DAY_US
    queries, total = labeled_queries(data, boundary)
    if not len(queries):
        raise ValueError(f"No targets for day {day}")
    targets = queries["targets"].to_list()
    n = len(targets)
    relevant = np.array([len(t) for t in targets])
    sizes = np.zeros(n, dtype=np.int32)
    x = np.zeros((n, 100, len(FEATURES)), dtype=np.float32)
    y = np.zeros((n, 100), dtype=np.uint8)
    for positions, rows in batches(store, queries, boundary, neighbors=neighbors):
        for q, (items, features) in zip(positions, rows):
            sizes[q] = len(items)
            x[q, :len(items)] = features
            y[q, :len(items)] = np.isin(items, targets[q])
    used = np.arange(100) < sizes[:, None]
    features, labels = x[used], y[used]
    report, _ = metrics(labels, features[:, FEATURES.index("source_score")], sizes, relevant, total)
    print(f"Day {day}, {perf_counter()-start:.1f}s, {report}", flush=True)
    np.savez(output / f"day{day}.npz", x=features, y=labels, sizes=sizes,
             relevant=relevant, total=total, cutoff=boundary)
