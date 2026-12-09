"""Кандидаты: item-to-item, история пользователя и популярность.

Индекс учится только на прошлом. Соседи вычисляются по общим пользователям
с понижением веса очень активных пользователей и популярных объявлений.
Плотной матрицы item x item нет; в памяти только разреженные взаимодействия.
"""

from collections import OrderedDict
import gc
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from .data import DAY_US, HOUR_US, KEYS, TIME, history

LOG = logging.getLogger(__name__)
FEATURES = [
    "i2i_anchor", "i2i_user", "user_weight", "user_recency_hours",
    "user_views", "user_favorites", "log_popularity", "log_views_7d",
    "log_favorites_7d", "log_messages_7d", "log_views_1d",
    "smoothed_message_rate", "same_location", "anchor_age_hours",
    "user_history_size",
]
STAT_NAMES = ["views", "favorites", "messages", "views_1d"]


def _save_arrays(directory: Path, **arrays: np.ndarray) -> None:
    for name, array in arrays.items():
        np.save(directory / f"{name}.npy", array, allow_pickle=False)


def fit_index(catalog_path: Path, history_path: Path, directory: Path,
              cutoff: int, days: int = 7, max_user_items: int = 40) -> None:
    """Сохраняет обученный retrieval-индекс и признаки на момент cutoff.

    7 дней ограничивают размер и устаревание графа. Ограничение 40 применяется
    только к графу/интересам, НИКОГДА не к запрету ранее отправленных сообщений.
    """
    directory.mkdir(parents=True, exist_ok=True)
    LOG.info("Building index at cutoff=%d", cutoff)
    catalog = pl.read_parquet(catalog_path)
    if catalog["item_id"].n_unique() != catalog.height:
        raise ValueError("catalog.item_id must be unique")
    if catalog["item_id"].null_count():
        raise ValueError("Catalog item IDs must not be null")
    # Без региона/микрокатегории нельзя доказать допустимость рекомендации.
    missing_group = catalog.height - catalog.drop_nulls(KEYS).height
    catalog = catalog.drop_nulls(KEYS).sort("item_id").with_row_index("idx")
    if catalog["location_id"].null_count():
        raise ValueError("Missing location_id is not supported")
    LOG.info("Excluded %d catalog items with missing eligibility metadata", missing_group)
    n_items = catalog.height
    _save_arrays(directory, **{
        name: catalog[name].to_numpy() for name in ["item_id", *KEYS, "location_id"]
    })

    recent = history(history_path, cutoff, days)
    stats = recent.group_by("item_id").agg(
        (pl.col("event_type") == "view").sum().alias("views"),
        (pl.col("event_type") == "favorite").sum().alias("favorites"),
        (pl.col("event_type") == "first_text_message").sum().alias("messages"),
        ((pl.col("event_type") == "view") & (pl.col(TIME) >= cutoff - DAY_US))
        .sum().alias("views_1d"),
    ).collect(engine="streaming")
    stats = catalog.select("item_id").join(
        stats, on="item_id", how="left", maintain_order="left"
    ).fill_null(0)
    values = stats.select(STAT_NAMES).to_numpy().astype(np.float32)
    # У сообщения и избранного больший вес, чем у просмотра.
    popularity = values @ np.array([1., 3., 8., 2.], dtype=np.float32)
    _save_arrays(directory, stats=values, popularity=popularity)
    del values, stats
    LOG.info("Item statistics ready; preparing popularity pools")
    ranked = catalog.with_columns(pl.Series("score", popularity)).sort(
        [*KEYS, "score", "item_id"], descending=[False, False, True, False]
    )
    ranked.group_by(KEYS, maintain_order=True).agg(pl.col("idx").head(300)).write_parquet(
        directory / "popular.parquet"
    )
    ranked.group_by([*KEYS, "location_id"], maintain_order=True).agg(
        pl.col("idx").head(30)
    ).write_parquet(directory / "local_popular.parquet")
    del ranked, popularity
    gc.collect()

    LOG.info("Aggregating recent user/item interactions")
    interactions = recent.group_by("user_id", "item_id").agg(
        pl.col(TIME).max().alias("last_time"),
        (pl.col("event_type") == "view").sum().cast(pl.UInt32).alias("views"),
        (pl.col("event_type") == "favorite").sum().cast(pl.UInt32).alias("favorites"),
        (pl.col("event_type") == "first_text_message").sum().cast(pl.UInt32).alias("messages"),
    ).collect(engine="streaming")
    interactions = (
        interactions.join(catalog.select("item_id", "idx"), on="item_id", how="inner")
        .sort(["user_id", "last_time", "item_id"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True).head(max_user_items)
        .sort("user_id", "idx")
    )
    del catalog
    gc.collect()
    users, counts = np.unique(interactions["user_id"].to_numpy(), return_counts=True)
    indptr = np.r_[0, counts.cumsum()].astype(np.int64)
    indices = interactions["idx"].to_numpy().astype(np.int32)
    recency = ((cutoff - interactions["last_time"].to_numpy()) / HOUR_US).astype(np.float32)
    views = interactions["views"].to_numpy().astype(np.float32)
    favorites = interactions["favorites"].to_numpy().astype(np.float32)
    messages = interactions["messages"].to_numpy().astype(np.float32)
    weights = ((1 + np.log1p(views) + 2 * (favorites > 0) + 3 * (messages > 0))
               * np.exp2(-recency / 72)).astype(np.float32)
    _save_arrays(directory, users=users, user_indptr=indptr, user_indices=indices,
                 user_weights=weights, user_recency=recency, user_views=views,
                 user_favorites=favorites)
    # Нормализация не даёт пользователю с десятками действий доминировать.
    normalized = weights / np.repeat(np.sqrt(counts), counts).astype(np.float32)
    user_item = sparse.csr_matrix((normalized, indices, indptr), shape=(len(users), n_items))
    item_user = user_item.T.tocsr()
    _save_arrays(directory, graph_weights=normalized, item_indptr=item_user.indptr,
                 item_users=item_user.indices, item_weights=item_user.data,
                 item_norm=np.sqrt(np.asarray(item_user.power(2).sum(axis=1)).ravel()))
    LOG.info("Sparse graph: %d users, %d interactions", len(users), len(indices))
    del interactions, user_item, item_user, normalized, weights, indices, indptr
    gc.collect()

    LOG.info("Saving message exclusions from the entire pre-cutoff history")
    contacts = (
        history(history_path, cutoff)
        .filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id").unique().sort("user_id", "item_id")
        .collect(engine="streaming")
    )
    contact_users, counts = np.unique(contacts["user_id"].to_numpy(), return_counts=True)
    _save_arrays(directory, contact_users=contact_users,
                 contact_indptr=np.r_[0, counts.cumsum()].astype(np.int64),
                 contact_items=contacts["item_id"].to_numpy())
    manifest = {
        "format_version": 1, "cutoff_us": cutoff, "lookback_days": days,
        "max_user_items": max_user_items, "catalog_items": n_items,
        "excluded_missing_group": missing_group,
        "features": FEATURES,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOG.info("Index saved: %s", directory)


class Recommender:
    def __init__(self, directory: Path, cache_size: int = 20_000):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.cutoff = self.manifest["cutoff_us"]
        for file in directory.glob("*.npy"):
            setattr(self, file.stem, np.load(file, mmap_mode="r", allow_pickle=False))
        self.popular = self._load_pools("popular.parquet", KEYS)
        self.local_popular = self._load_pools("local_popular.parquet", [*KEYS, "location_id"])
        self.cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.cache_size = cache_size

    def _load_pools(self, filename: str, keys: list[str]) -> dict:
        frame = pl.read_parquet(self.directory / filename)
        return {tuple(row[:-1]): np.asarray(row[-1], dtype=np.int32)
                for row in frame.select(*keys, "idx").iter_rows()}

    def item_index(self, item_id: int) -> int | None:
        return self._row(self.item_id, item_id)

    @staticmethod
    def _row(sorted_ids: np.ndarray, key: int) -> int | None:
        bounds = np.iinfo(sorted_ids.dtype)
        if not bounds.min <= key <= bounds.max:
            return None
        # Совпадающий dtype предотвращает копию многомиллионного int32 массива.
        pos = int(np.searchsorted(sorted_ids, sorted_ids.dtype.type(key)))
        return pos if pos < len(sorted_ids) and sorted_ids[pos] == key else None

    def contacted(self, user_id: int) -> set[int]:
        row = self._row(self.contact_users, user_id)
        if row is None:
            return set()
        start, end = self.contact_indptr[row:row + 2]
        return set(self.contact_items[start:end].tolist())

    def user_history(self, user_id: int) -> tuple[np.ndarray, slice]:
        row = self._row(self.users, user_id)
        if row is None:
            return np.empty(0, dtype=np.int32), slice(0, 0)
        start, end = self.user_indptr[row:row + 2]
        return self.user_indices[start:end], slice(int(start), int(end))

    def neighbors(self, anchor: int, limit: int = 100) -> tuple[np.ndarray, np.ndarray]:
        if anchor in self.cache:
            self.cache.move_to_end(anchor)
            return self.cache[anchor]
        start, end = self.item_indptr[anchor:anchor + 2]
        users = self.item_users[start:end]
        strengths = self.item_weights[start:end]
        # Ограничиваем худший случай для сверхпопулярного объявления.
        if len(users) > 300:
            order = np.lexsort((users, -strengths))[:300]
            users, strengths = users[order], strengths[order]
        if len(users) == 0:
            result = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
        else:
            starts, ends = self.user_indptr[users], self.user_indptr[users + 1]
            lengths = ends - starts
            # Разворачиваем только строки общих пользователей, без dense item-вектора.
            offsets = np.repeat(starts - np.r_[0, lengths.cumsum()[:-1]], lengths)
            positions = np.arange(int(lengths.sum())) + offsets
            candidates = self.user_indices[positions]
            scores = self.graph_weights[positions] * np.repeat(strengths, lengths)
            valid = ((self.microcat_id[candidates] == self.microcat_id[anchor])
                     & (self.region_id[candidates] == self.region_id[anchor])
                     & (candidates != anchor))
            candidates, scores = candidates[valid], scores[valid]
            unique, inverse = np.unique(candidates, return_inverse=True)
            sums = np.bincount(inverse, weights=scores).astype(np.float64)
            # Cosine с регуляризацией: случайная единственная связь не равна 1.
            sums /= (self.item_norm[anchor] * self.item_norm[unique] + 2.)
            order = np.lexsort((self.item_id[unique], -sums))[:limit]
            result = unique[order].astype(np.int32), sums[order].astype(np.float32)
        self.cache[anchor] = result
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result

    def candidates(self, user_id: int, anchor_id: int, anchor_time: int,
                   limit: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Возвращает допустимых кандидатов и признаки, без будущих событий."""
        anchor = self.item_index(anchor_id)
        if anchor is None:
            return np.empty(0, np.int32), np.empty((0, len(FEATURES)), np.float32)
        if anchor_time >= self.cutoff:
            raise ValueError("Anchor must be earlier than the model's common cutoff")
        group = (int(self.microcat_id[anchor]), int(self.region_id[anchor]))
        location = int(self.location_id[anchor])
        blocked = self.contacted(user_id)
        all_personal, section = self.user_history(user_id)
        eligible = ((self.microcat_id[all_personal] == group[0])
                    & (self.region_id[all_personal] == group[1]))
        personal = all_personal[eligible]
        weights = self.user_weights[section][eligible]
        recency = self.user_recency[section][eligible]
        views = self.user_views[section][eligible]
        favorites = self.user_favorites[section][eligible]
        anchor_candidates, anchor_scores = self.neighbors(anchor)
        # Дополнительные i2i-источники учитывают текущий интерес пользователя.
        user_scores: dict[int, float] = {}
        for seed in personal[np.lexsort((self.item_id[personal], recency))[:2]]:
            if seed == anchor:
                continue
            ids, scores = self.neighbors(int(seed))
            for item, score in zip(ids, scores):
                user_scores[int(item)] = max(user_scores.get(int(item), 0.), float(score))
        pool = np.unique(np.concatenate([
            personal, anchor_candidates, np.fromiter(user_scores, dtype=np.int32),
            self.popular.get(group, np.empty(0, np.int32)),
            self.local_popular.get((*group, location), np.empty(0, np.int32)),
        ])).astype(np.int32)
        pool = np.array([i for i in pool if i != anchor and int(self.item_id[i]) not in blocked],
                        dtype=np.int32)
        if not len(pool):
            return pool, np.empty((0, len(FEATURES)), np.float32)
        positions = {int(item): j for j, item in enumerate(pool)}
        features = np.zeros((len(pool), len(FEATURES)), dtype=np.float32)
        features[:, 3] = 24 * (self.manifest["lookback_days"] + 1)
        for ids, scores, column in [(anchor_candidates, anchor_scores, 0),
                                    (list(user_scores), list(user_scores.values()), 1)]:
            for item, score in zip(ids, scores):
                if int(item) in positions:
                    features[positions[int(item)], column] = score
        for item, weight, age, view, favorite in zip(personal, weights, recency, views, favorites):
            if int(item) in positions:
                features[positions[int(item)], 2:6] = weight, age, view, favorite
        stats = self.stats[pool]
        features[:, 6] = np.log1p(self.popularity[pool])
        features[:, 7:11] = np.log1p(stats)
        features[:, 11] = (stats[:, 2] + 0.2) / (stats[:, 0] + 20.)
        features[:, 12] = self.location_id[pool] == location
        features[:, 13] = (self.cutoff - anchor_time) / HOUR_US
        features[:, 14] = len(all_personal)
        # Разнообразие источников в top-100: сохраняем личную историю и часть i2i.
        heuristic = self.baseline_scores(features)
        order = np.lexsort((self.item_id[pool], -heuristic))
        priority = list(np.flatnonzero(features[:, 2] > 0))
        priority += [i for i in np.argsort(-features[:, 0], kind="stable")
                     if features[i, 0] > 0][:30]
        priority += [i for i in np.argsort(-features[:, 1], kind="stable")
                     if features[i, 1] > 0][:15]
        chosen = list(dict.fromkeys(priority + order.tolist()))[:limit]
        selected = np.asarray(chosen, dtype=np.int32)
        selected = selected[np.lexsort((self.item_id[pool[selected]], -heuristic[selected]))]
        return pool[selected], features[selected]

    @staticmethod
    def baseline_scores(features: np.ndarray) -> np.ndarray:
        return (3 * np.log1p(features[:, 2]) + 4 * features[:, 0]
                + 2 * features[:, 1] + .15 * features[:, 6] + .3 * features[:, 12])
