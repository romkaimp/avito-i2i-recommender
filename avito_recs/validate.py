"""Независимая проверка CSV по исходному каталогу, запросам и истории."""

import csv
from pathlib import Path

import polars as pl

from .data import KEYS, history


def validate_answer(answer: Path, requests_path: Path, catalog_path: Path,
                    history_path: Path, cutoff: int = 0) -> dict:
    requests = pl.read_parquet(requests_path)
    if requests["request_id"].n_unique() != requests.height:
        raise ValueError("Duplicate request_id in input requests")
    request_ids, pairs = [], []
    short = 0
    with answer.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["request_id", "item_ids"]:
            raise ValueError("Expected CSV header: request_id,item_ids")
        for row in reader:
            if None in row or row["item_ids"] is None:
                raise ValueError("Malformed CSV row")
            ids = [int(value) for value in row["item_ids"].split()]
            if len(ids) > 10 or len(ids) != len(set(ids)):
                raise ValueError(f"Duplicates or more than 10 items: {row['request_id']}")
            request_ids.append(row["request_id"])
            pairs.extend((row["request_id"], item) for item in ids)
            short += len(ids) < 10
    if len(set(request_ids)) != len(request_ids) or set(request_ids) != set(requests["request_id"]):
        raise ValueError("CSV must contain every request exactly once")
    if not pairs:
        return {"rows": len(request_ids), "recommendations": 0, "rows_shorter_than_10": short}
    items = pl.DataFrame(pairs, schema={"request_id": pl.String, "item_id": pl.Int64}, orient="row")
    catalog = pl.scan_parquet(catalog_path)
    check = items.lazy().join(requests.lazy(), on="request_id").join(
        catalog, on="item_id", how="left"
    ).join(catalog.select(pl.col("item_id").alias("anchor_item_id"),
                          *[pl.col(key).alias(f"anchor_{key}") for key in KEYS]),
           on="anchor_item_id", how="left").collect(engine="streaming")
    invalid = check.filter(
        (pl.col("item_id") == pl.col("anchor_item_id"))
        | pl.col("microcat_id").is_null() | pl.col("anchor_microcat_id").is_null()
        | pl.col("region_id").is_null() | pl.col("anchor_region_id").is_null()
        | (pl.col("microcat_id") != pl.col("anchor_microcat_id"))
        | (pl.col("region_id") != pl.col("anchor_region_id"))
    )
    if invalid.height:
        raise ValueError(f"{invalid.height} inactive / wrong group / anchor recommendations")
    contacted = history(history_path, cutoff).filter(pl.col("event_type") == "first_text_message")
    violations = (check.lazy().select("user_id", "item_id").join(
        contacted.select("user_id", "item_id"), on=["user_id", "item_id"], how="semi"
    ).select(pl.len()).collect(engine="streaming").item())
    if violations:
        raise ValueError(f"{violations} recommendations already contacted by the user")
    return {"rows": len(request_ids), "recommendations": len(pairs), "rows_shorter_than_10": short}
