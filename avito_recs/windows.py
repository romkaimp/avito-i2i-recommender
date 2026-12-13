"""Исторические запросы, ответы и оценка на общей временной границе."""

from pathlib import Path

import numpy as np
import polars as pl

from .data import KEYS, TIME, future_messages, history


def labeled_queries(data: Path, cutoff: int) -> tuple[pl.DataFrame, int]:
    """Последний просмотр за 6 часов на пользователя, микрокатегорию и регион.

    Будущие события нужны только для разметки. Группы без целей не влияют
    на градиент ранжирования, но учитываются в общем числе запросов.
    """
    source = data / "history.parquet"
    catalog = pl.read_parquet(data / "catalog.parquet").drop_nulls(KEYS)
    groups = ["user_id", *KEYS]
    anchors = (
        history(source, cutoff, .25)
        .filter(pl.col("event_type") == "view")
        .select("user_id", "item_id", TIME).collect()
        .join(catalog, on="item_id")
        .sort([TIME, "item_id"])
        .group_by(groups)
        .agg(pl.col("item_id").last().alias("anchor_item_id"),
             pl.col(TIME).last().alias("anchor_view_offset_us"))
    )
    past = (history(source, cutoff)
            .filter(pl.col("event_type") == "first_text_message")
            .select("user_id", "item_id").collect(engine="streaming"))
    targets = (future_messages(source, cutoff)
               .join(past, on=["user_id", "item_id"], how="anti")
               .join(catalog, on="item_id"))
    labeled = (anchors.join(targets, on=groups)
               .filter(pl.col("anchor_item_id") != pl.col("item_id"))
               .group_by("user_id", "anchor_item_id", "anchor_view_offset_us")
               .agg(pl.col("item_id").sort().alias("targets"))
               .sort("user_id", "anchor_item_id"))
    return labeled, anchors.height


def metrics(labels, scores, sizes, relevant, total):
    """Считаем IDCG и Recall по всем допустимым целям, включая не найденные."""
    scores = np.asarray(scores, dtype=float)
    discounts = 1 / np.log2(np.arange(2, 12))
    ndcg = np.zeros(len(sizes))
    recall = np.zeros(len(sizes))
    pos = 0
    for i, (n, count) in enumerate(zip(sizes, relevant)):
        y = labels[pos:pos + n]
        order = np.argsort(-scores[pos:pos + n], kind="stable")[:100]
        if count:
            ndcg[i] = (y[order[:10]] @ discounts[:len(order)]) / discounts[:count].sum()
            recall[i] = y[order].sum() / count
        pos += n
    return {
        "queries": total,
        "with_targets": len(sizes),
        "ndcg10": ndcg.mean(),
        "recall100": recall.mean(),
        "ndcg10_all": ndcg.sum() / total,
        "recall100_all": recall.sum() / total,
    }, ndcg
