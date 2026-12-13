"""Компактная история, отсортированная по группе каталога, пользователю и объявлению."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from .data import DAY_US, KEYS, TIME, history
from .timeline import prepare_timeline
from .transfer import prepare_transfer


def prepare(data: Path, folder: Path, cutoff: int = 0):
    """Предобработка без меток. Номер группы задаётся только снимком каталога."""
    folder.mkdir(exist_ok=True, parents=True)
    catalog = pl.read_parquet(data / "catalog.parquet")
    if catalog["item_id"].null_count() or catalog["item_id"].n_unique() != len(catalog):
        raise ValueError("Expected unique, non-null catalog IDs")
    catalog = catalog.drop_nulls(KEYS).sort(*KEYS, "item_id")
    new_group = pl.any_horizontal(pl.col(k) != pl.col(k).shift() for k in KEYS)
    catalog = catalog.with_columns(new_group.fill_null(True).cum_sum().alias("group"))
    catalog = catalog.with_columns(pl.int_range(pl.len(), dtype=pl.Int32).over("group").alias("item"))
    catalog = catalog.select("group", "item", "item_id", "location_id")
    catalog.write_parquet(folder / "catalog.parquet")
    mapping = catalog.select("item_id", "group", "item")
    counts = np.zeros(int(catalog["group"].max()) + 1, dtype=np.int64)
    # Обрабатываем частями, чтобы не загружать строковые события за 28 дней в RAM.
    first = pl.scan_parquet(data / "history.parquet").select(pl.col(TIME).min()).collect().item()
    event_code = pl.col("event_type").replace_strict(
        {"view": 0, "favorite": 1, "first_text_message": 2}, return_dtype=pl.Int8
    )
    blocks = []
    for stop in range(cutoff, first, -4 * DAY_US):
        frame = (history(data / "history.parquet", stop, 4)
                 .select("user_id", "item_id", TIME, event_code.alias("kind"))
                 .collect(engine="streaming").join(mapping, on="item_id")
                 .select("group", "user_id", "item", TIME, "kind"))
        counts += np.bincount(frame["group"].to_numpy(), minlength=len(counts))
        blocks.append(frame)
        print(f"Read {len(frame)} events in 4-day block ending at {stop}", flush=True)
    events = pl.concat(blocks).sort("group", "user_id", "item", TIME, "kind")
    del blocks
    for col in ["user_id", "item", TIME, "kind"]:
        np.save(folder / f"{col}.npy", events[col].to_numpy())
    np.save(folder / "offsets.npy", np.r_[0, counts.cumsum()])
    (folder / "snapshot.json").write_text(json.dumps({"cutoff": cutoff, "first": first}))
    del events, mapping, catalog, frame
    prepare_timeline(data, folder, cutoff)
    prepare_transfer(folder)


class Store:
    """Общие массивы открываются через mmap, в памяти обрабатывается одна группа."""

    def __init__(self, folder):
        self.folder = folder
        self.catalog = pl.read_parquet(folder / "catalog.parquet")
        self.offsets = np.load(folder / "offsets.npy")
        self.snapshot = json.loads((folder / "snapshot.json").read_text())
        self.events = [np.load(folder / f"{col}.npy", mmap_mode="r")
                       for col in ["user_id", "item", TIME, "kind"]]

    def past(self, group, cutoff):
        start, end = self.offsets[group:group + 2]
        u, i, t, kind = (a[start:end] for a in self.events)
        mask = t < cutoff
        return u[mask], i[mask], (cutoff - t[mask]) / 3_600_000_000, kind[mask]
