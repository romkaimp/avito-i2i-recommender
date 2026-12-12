"""Поиск кандидатов и признаки внутри одной микрокатегории и региона."""

import numpy as np
from scipy.sparse import csr_matrix

HORIZONS = (1, 6, 24, 72, 168)
ACTIONS = ("views", "favorites", "messages")
ITEM_FEATURES = [
    "audience", "first_age_h", "last_age_h", "views", "favorites", "messages",
    *[f"{name}_{h}h" for h in HORIZONS for name in ACTIONS],
    "conversion", "recent_conversion", "trend", "demand", "audience_24h",
]
GRAPH_FEATURES = ["anchor_overlap", "profile_overlap", "profile_to_contact",
                  "anchor_similarity", "profile_similarity"]
FEATURES = ITEM_FEATURES + GRAPH_FEATURES + [
    "seen", "my_views", "my_favorites", "my_age_h", "my_first_age_h",
    "my_favorite_age_h", "before_anchor_h", "my_order", "same_location",
    "location_visits", "location_favorites", "location_contacts", "location_share",
    "user_items", "user_contacts", "user_favorites", "anchor_views", "anchor_favorite",
    "anchor_contact", "anchor_age_h", "anchor_audience", "source_score",
]


def popular_pools(locations, demand, ids):
    """Топы региона и локаций. При равенстве популярности решает item_id."""
    order = np.lexsort((ids, -demand))
    by_location = order[np.argsort(locations[order], kind="stable")]
    loc, start = np.unique(locations[by_location], return_index=True)
    end = np.r_[start[1:], len(order)]
    local = {key: by_location[a:min(a + 80, b)] for key, a, b in zip(loc, start, end)}
    return order, local


def item_stats(n, items, age, kind, pairs, last):
    """Динамика спроса. Отдельно считаем охват, просмотры, избранное и контакты."""
    def counts(indices):
        return np.bincount(indices, minlength=n).astype(np.float32)

    audience = counts(pairs)
    first = np.zeros(n, np.float32)
    latest = np.full(n, 999., np.float32)
    np.maximum.at(first, items, age)
    np.minimum.at(latest, items, age)
    by_action = [counts(items[kind == k]) for k in range(3)]
    recent = {}
    for h in HORIZONS:
        mask = age <= h
        code = items[mask] * 3 + kind[mask]
        recent[h] = np.bincount(code, minlength=3 * n).reshape(n, 3).astype(np.float32)
    views, favorites, contacts = by_action
    day_views, day_fav, day_msg = recent[24].T
    conversion = (contacts + .4) / (audience + 15)
    day_conversion = (day_msg + .25) / (day_views + 10)
    trend = (recent[6][:, 0] + 1) / (recent[72][:, 0] + 5)
    # Эвристика используется только для отбора. Итоговые веса учит CatBoost.
    demand = sum(recent[h] @ np.array([1., 3., 12.], np.float32) * w
                 for h, w in zip(HORIZONS, [2., 2., 1., .25, .05]))
    demand = np.log1p(demand) + 1.4 * trend + 3 * day_conversion + 2 * conversion
    daily = counts(pairs[last <= 24])
    stats = np.column_stack([audience, first, latest, *by_action, *recent.values(),
                             conversion, day_conversion, trend, demand, daily])
    return stats, demand


class Group:
    """Внутри группы ID объявлений плотные. Все события уже ограничены отсечением."""

    def __init__(self, ids, locations, events):
        self.ids, self.locations = ids, locations
        users, items, age, kind = events
        n = len(ids)
        # События отсортированы по user, item, time. Одна строка на пару.
        start = np.flatnonzero(np.r_[True, (users[1:] != users[:-1]) | (items[1:] != items[:-1])])
        last = np.r_[start[1:], len(items)] - 1
        self.users, lengths = np.unique(users[start], return_counts=True)
        self.ptr = np.r_[0, lengths.cumsum()]
        self.items = items[start]
        self.age, self.first = age[last], age[start]
        self.views, self.fav, self.msg = [
            np.add.reduceat((kind == k).astype(np.int32), start) for k in range(3)
        ]
        self.fav_age = np.minimum.reduceat(np.where(kind == 1, age, 999.), start)
        self.stats, self.demand = item_stats(n, items, age, kind, self.items, self.age)
        self.popular, self.local = popular_pools(locations, self.demand, ids)

        def matrix(values):
            return csr_matrix((values.astype(np.float32), self.items.copy(), self.ptr.copy()),
                              shape=(len(lengths), n))

        # Слишком широкие профили оставляем для персонализации и фильтров,
        # но не используем как источник похожести для остальных пользователей.
        activity = np.repeat(lengths, lengths)
        strength = 1 + .35 * np.log1p(self.views) + .7 * (self.fav > 0) + (self.msg > 0)
        weight = strength * np.exp2(-self.age / 168) / np.power(activity + 3, .4)
        weight[activity > 160] = 0
        self.graph = matrix(weight)
        self.graph.eliminate_zeros()
        self.inverse = self.graph.T.tocsr()
        self.norm = np.sqrt(np.asarray(self.graph.power(2).sum(axis=0)).ravel() + 1)
        self.contacts = matrix((self.msg > 0) * np.exp2(-self.age / 168))
        self.contacts.eliminate_zeros()
        self.profile = matrix(strength * np.exp2(-self.age / 36) / self.norm[self.items])
        self.profile.data[self.profile.data < .015] = 0
        self.profile.eliminate_zeros()

    def overlaps(self, rows, anchors):
        """Считаем только строки нужных запросов, без полной матрицы item × item."""
        direct = self.inverse[anchors]
        shared = (self.profile[rows.clip(min=0)] @ self.inverse).tocsr()
        # Собственные действия хранятся в отдельных признаках.
        for matrix in [direct, shared]:
            owners = np.repeat(rows, np.diff(matrix.indptr))
            matrix.data[matrix.indices == owners] = 0
            matrix.eliminate_zeros()
        return direct @ self.graph, shared @ self.graph, shared @ self.contacts

    def batch(self, users, anchors, anchor_hours):
        rows = np.searchsorted(self.users, users)
        known = (rows < len(self.users)) & (self.users[rows.clip(max=len(self.users)-1)] == users)
        matrices = self.overlaps(np.where(known, rows, -1), anchors)
        for j, (row, anchor, hours) in enumerate(zip(rows, anchors, anchor_hours)):
            edges = []
            for matrix in matrices:
                s = slice(*matrix.indptr[j:j + 2])
                edges.append((matrix.indices[s], matrix.data[s]))
            if not known[j]:
                # Новый покупатель получает соседей anchor, без чужого профиля.
                edges[1:] = [(np.empty(0, int), np.empty(0))] * 2
            yield self.candidates(row if known[j] else None, anchor, hours, edges)

    def candidates(self, row, anchor, hours, edges):
        section = slice(0, 0) if row is None else slice(*self.ptr[row:row + 2])
        mine = self.items[section]
        blocked = mine[self.msg[section] > 0]
        location = self.locations[anchor]
        pool = np.unique(np.concatenate([
            self.popular[:160 + len(blocked)], self.local[location], mine,
            *[indices for indices, _ in edges],
        ]))
        pool = pool[(pool != anchor) & ~np.isin(pool, blocked)]
        if not len(pool):
            return self.ids[pool], np.empty((0, len(FEATURES)), np.float32)
        graph = np.zeros((len(pool), 5), np.float32)
        for k, (indices, values) in enumerate(edges):
            positions = np.searchsorted(pool, indices)
            valid = pool[positions.clip(max=len(pool)-1)] == indices
            graph[positions[valid], k] = values[valid]
        graph[:, 3] = graph[:, 0] / self.norm[pool] / self.norm[anchor]
        graph[:, 4] = graph[:, 1] / self.norm[pool]
        locs = self.locations[pool]
        personal = np.isin(pool, mine)
        same = locs == location
        score = (self.demand[pool] + 2 * same + 15 * personal
                 + 2 * np.log1p(graph[:, 0]) + 3 * np.log1p(graph[:, 1])
                 + 3 * np.log1p(graph[:, 2]) + 5 * graph[:, 3] + 4 * graph[:, 4])
        best = np.lexsort((self.ids[pool], -score))[:100]
        chosen = pool[best]
        features = self.describe(section, anchor, hours, chosen, score[best])
        x = np.column_stack([self.stats[chosen], graph[best], features]).astype(np.float32)
        return self.ids[chosen], x

    def describe(self, section, anchor, hours, chosen, score):
        """События покупателя по объявлению, предпочтения по локациям, контекст."""
        items = self.items[section]
        views, fav, msg = self.views[section], self.fav[section], self.msg[section]
        age = self.age[section]
        loc = self.locations[items]
        out = np.zeros((len(chosen), 22), dtype=np.float32)
        out[:, 3:8] = 999
        if len(items):
            pos = np.searchsorted(items, chosen).clip(max=len(items)-1)
            seen = items[pos] == chosen
            ix = pos[seen]
            order = np.argsort(np.argsort(age, kind="stable"), kind="stable")
            out[seen, :8] = np.column_stack([
                np.ones(len(ix)), views[ix], fav[ix], age[ix], self.first[section][ix],
                self.fav_age[section][ix], age[ix] - hours, order[ix],
            ])
            same = self.locations[chosen, None] == loc
            out[:, 9] = same.sum(axis=1)
            out[:, 10] = same @ fav
            out[:, 11] = same @ msg
            out[:, 12] = out[:, 9] / len(items)
            out[:, 13:16] = len(items), msg.sum(), fav.sum()
            i = np.searchsorted(items, anchor)
            if i < len(items) and items[i] == anchor:
                out[:, 16:19] = views[i], fav[i], msg[i]
        out[:, 8] = self.locations[chosen] == self.locations[anchor]
        out[:, 19:21] = hours, self.stats[anchor, 0]
        out[:, 21] = score
        return out
