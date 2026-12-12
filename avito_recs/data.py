"""Чтение Parquet и временные срезы. Все интервалы имеют вид [start, cutoff)."""

from pathlib import Path

import polars as pl

DAY_US = 86_400_000_000
HOUR_US = DAY_US // 24
TIME = "event_time_offset_us"
KEYS = ["microcat_id", "region_id"]


def history(path: Path, cutoff: int, days: float | None = None) -> pl.LazyFrame:
    frame = pl.scan_parquet(path).filter(pl.col(TIME) < cutoff)
    if days is not None:
        frame = frame.filter(pl.col(TIME) >= cutoff - int(days * DAY_US))
    return frame


def time_bounds(path: Path) -> tuple[int, int]:
    row = pl.scan_parquet(path).select(
        pl.col(TIME).min().alias("start"), pl.col(TIME).max().alias("end")
    ).collect().row(0)
    if row[0] is None:
        raise ValueError("History is empty")
    return int(row[0]), int(row[1])


def future_messages(path: Path, cutoff: int) -> pl.DataFrame:
    return (
        pl.scan_parquet(path)
        .filter(
            (pl.col(TIME) >= cutoff)
            & (pl.col(TIME) < cutoff + DAY_US)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
        .collect(engine="streaming")
    )
