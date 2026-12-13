"""Общий путь расчёта кандидатов для исторических срезов и инференса."""

from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from .data import DAY_US, HOUR_US, TIME
from .neighbors import Neighbors, find_neighbors
from .retrieval import CORE, FEATURES, WIDTH, Group
from .store import Store
from .transfer import Transfer
from .windows import labeled_queries, metrics


def base_batches(store, queries, cutoff, batch_size=512, neighbors=None):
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
                chosen = ids[order[order != a][:WIDTH]]
                yield [q], [(chosen, np.zeros((len(chosen), len(CORE)), np.float32))]
            continue
        model = Group(item_id[part], location[part], events)
        for block in frame.iter_slices(batch_size):
            hours = (cutoff - block["anchor_view_offset_us"].to_numpy()) / HOUR_US
            rows = model.batch(block["user_id"].to_numpy(), block["item"].to_numpy(),
                               hours, neighbors, cutoff)
            yield block["q"].to_list(), list(rows)
        del model


def batches(store, queries, cutoff, batch_size=256, neighbors=None, graph=None, extended=True):
    """Считаем перенос между рынками сразу для нескольких малых групп."""
    if cutoff > store.snapshot["cutoff"]:
        raise ValueError("Index ends before the requested cutoff")
    source = base_batches(store, queries, cutoff, batch_size, neighbors)
    if not extended:
        yield from source
        return

    transfer = Transfer(store.folder, cutoff, graph)
    buyers = queries["user_id"].to_numpy()
    positions, rows = [], []

    def enrich():
        sizes = np.array([len(ids) for ids, _ in rows])
        items = np.concatenate([ids for ids, _ in rows])
        extra = transfer.describe(buyers[positions], items, sizes)
        parts = np.split(extra, sizes.cumsum()[:-1])
        return [(ids, np.column_stack([x, z])) for (ids, x), z in zip(rows, parts, strict=True)]

    for ids, candidates in source:
        positions.extend(ids)
        rows.extend(candidates)
        if len(rows) >= 256:
            yield positions, enrich()
            positions, rows = [], []
    if rows:
        yield positions, enrich()


def make_fold(data: Path, output: Path, day: int, cutoff: int = 0):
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
    x = np.zeros((n, WIDTH, len(FEATURES)), dtype=np.float32)
    y = np.zeros((n, WIDTH), dtype=np.uint8)
    # Вторая разметка включает любое действие в целевые сутки. Будущие
    # события не участвуют ни в поиске, ни в вычислении входных признаков.
    action = np.zeros_like(y)
    future = (pl.scan_parquet(data / "history.parquet")
              .filter(pl.col(TIME).is_between(boundary, boundary + DAY_US, closed="left"))
              .select("user_id", "item_id").collect()
              .join(queries.select("user_id").unique(), on="user_id", how="semi")
              .group_by("user_id").agg(pl.col("item_id").unique()))
    following = dict(future.iter_rows())
    for positions, rows in batches(store, queries, boundary):
        for q, (items, features) in zip(positions, rows):
            sizes[q] = len(items)
            x[q, :len(items)] = features
            y[q, :len(items)] = np.isin(items, targets[q])
            action[q, :len(items)] = np.isin(items, following[queries["user_id"][q]])
    used = np.arange(WIDTH) < sizes[:, None]
    features, labels = x[used], y[used]
    report, _ = metrics(labels, -np.arange(len(labels)), sizes, relevant, total)
    print(f"Day {day}, {perf_counter()-start:.1f}s, retrieval {report}", flush=True)
    np.savez(output / f"day{day}.npz", x=features, y=labels, sizes=sizes,
             relevant=relevant, total=total, cutoff=boundary, seen_next=action[used])
