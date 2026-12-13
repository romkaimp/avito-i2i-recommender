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
    keys = ["user_id", "item_id"]
    personal = (past.join(targets.lazy(), on=keys, how="semi").unique()
                .collect(engine="streaming"))
    mine = targets.join(personal, on=keys, how="semi")
    cold = targets.join(active, on="item_id", how="anti")
    seen = np.bincount(mine["row"].to_numpy(), minlength=len(queries))
    unknown = np.bincount(cold["row"].to_numpy(), minlength=len(queries))
    cohorts = {
        "any_personal_history": seen > 0,
        "others_only": (seen == 0) & (unknown < counts),
        "no_history": unknown == counts,
    }
    results = {}
    for name, mask in cohorts.items():
        results[name] = dict(queries=int(mask.sum()), hits=int((ndcg[mask] > 0).sum()),
                             ndcg10=float(ndcg[mask].mean()) if mask.any() else None)

    # Сколько неразличимых по данным каталога вариантов есть у каждой холодной цели?
    keys = [*KEYS, "location_id"]
    unseen = (pl.read_parquet(data / "catalog.parquet").drop_nulls(KEYS)
              .join(active, on="item_id", how="anti"))
    supply = unseen.group_by(keys).len(name="equivalent")
    alternatives = cold.join(unseen, on="item_id").join(supply, on=keys, nulls_equal=True)
    return {
        "cutoff_us": boundary, "label_hours": 24, "targets": len(targets),
        "personal": len(mine), "cold": len(cold),
        "cold_supply_median": alternatives["equivalent"].median(),
        "cohorts": results,
    }


if __name__ == "__main__":
    folder = Path("artifacts/v4")
    result = json.dumps(diagnose(Path("data"), folder), indent=2)
    (folder / "diagnostics.json").write_text(result, encoding="utf-8")
    print(result)
