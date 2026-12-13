"""Анализ ошибок после оценки. В обучении и инференсе не используется."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from .data import KEYS, history
from .windows import labeled_queries


def diagnose(data: Path, folder: Path):
    """Разделяем цели по доступности истории на начало последнего дня."""
    with np.load(folder / "day1.npz") as fold:
        boundary = int(fold["cutoff"])
        relevant = fold["relevant"]
    queries, _ = labeled_queries(data, boundary)
    ndcg = np.load(folder / "ndcg_day1.npy")
    counts = queries["targets"].list.len().to_numpy()
    if not np.array_equal(counts, relevant) or len(ndcg) != len(queries):
        raise ValueError("Rebuild the fold and evaluate on the same dataset")
    targets = (queries.with_row_index("row").select("row", "user_id", "targets")
               .explode("targets").rename({"targets": "item_id"}))
    past = history(data / "history.parquet", boundary).select("user_id", "item_id")
    active = past.select("item_id").unique().collect(engine="streaming")
    # Для подсчёта аудитории достаточно истории целевых карточек.
    audience = (
        past.join(targets.lazy().select("item_id").unique(), on="item_id", how="semi")
        .group_by("item_id").agg(pl.col("user_id").n_unique().alias("viewers"))
        .collect(engine="streaming")
    )
    keys = ["user_id", "item_id"]
    personal = (past.join(targets.lazy(), on=keys, how="semi").unique()
                .collect(engine="streaming"))
    mine = targets.join(personal, on=keys, how="semi")
    cold = targets.join(active, on="item_id", how="anti")
    seen = np.bincount(mine["row"].to_numpy(), minlength=len(queries))
    unknown = np.bincount(cold["row"].to_numpy(), minlength=len(queries))
    sparse = targets.join(audience.filter(pl.col("viewers") <= 5), on="item_id")
    small = np.bincount(sparse["row"].to_numpy(), minlength=len(queries))
    cohorts = {
        "any_personal_history": seen > 0,
        "others_only": (seen == 0) & (unknown < counts),
        "no_history": unknown == counts,
        # Подгруппа others_only, её нельзя прибавлять к трём основным группам.
        "others_only_one_to_five": (seen == 0) & (small == counts),
    }
    results = {}
    for name, mask in cohorts.items():
        results[name] = {
            "queries": int(mask.sum()), "hits": int((ndcg[mask] > 0).sum()),
            "ndcg10": float(ndcg[mask].mean()) if mask.any() else None,
        }

    # Сколько неразличимых по данным каталога вариантов есть у каждой холодной цели?
    keys = [*KEYS, "location_id"]
    unseen = (pl.read_parquet(data / "catalog.parquet").drop_nulls(KEYS)
              .join(active, on="item_id", how="anti"))
    supply = unseen.group_by(keys).len(name="equivalent")
    alternatives = cold.join(unseen, on="item_id").join(supply, on=keys, nulls_equal=True)
    # Мысленный эксперимент. Допустим, заранее известно число целей в каждой
    # локации. Внутри неё считаем карточки без событий равновероятными.
    # Отдаём им все 10 позиций, даже если в запросе есть и другие цели.
    buckets = alternatives.group_by("row", *keys).agg(
        pl.len().alias("hits"), pl.col("equivalent").first()
    )
    discounts = 1 / np.log2(np.arange(2, 12))
    expected = np.zeros(len(queries))
    for group in buckets.partition_by("row"):
        row = group["row"][0]
        size = group["equivalent"].to_numpy()
        probability = group["hits"].to_numpy() / size
        weights = np.repeat(probability, size.clip(max=10))
        top = -np.sort(-weights)[:10]
        expected[row] = (top @ discounts[:len(top)]) / discounts[:counts[row]].sum()
    return {
        "cutoff_us": boundary, "label_hours": 24, "targets": len(targets),
        "personal": len(mine), "cold": len(cold),
        "cold_supply_median": alternatives["equivalent"].median(),
        "expected_cold_contribution_with_known_locations": float(expected.mean()),
        "cohorts": results,
    }


if __name__ == "__main__":
    folder = Path("artifacts/v5")
    result = json.dumps(diagnose(Path("data"), folder), indent=2)
    (folder / "diagnostics.json").write_text(result, encoding="utf-8")
    print(result)
