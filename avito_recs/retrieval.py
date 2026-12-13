"""Поиск кандидатов и признаки внутри одной микрокатегории и региона."""

import numpy as np
from scipy.sparse import csr_matrix

from .sessions import SESSION_FEATURES, SessionGraph, peer_stats
from .timeline import CONTEXT
from .transfer import NAMES as TRANSFER_FEATURES

WIDTH = 512

HORIZONS = (1, 6, 24, 72, 168)
ACTIONS = ("views", "favorites", "messages")
ITEM_FEATURES = [
    "audience", "first_age_h", "last_age_h", "views", "favorites", "messages",
    *[f"{name}_{h}h" for h in HORIZONS for name in ACTIONS],
    "conversion", "recent_conversion", "trend", "demand", "audience_24h",
]
GRAPH_FEATURES = ["anchor_overlap", "profile_overlap", "profile_to_contact",
                  "anchor_similarity", "profile_similarity"]
BASE = ITEM_FEATURES + GRAPH_FEATURES + [
    "seen", "my_views", "my_favorites", "my_age_h", "my_first_age_h",
    "my_favorite_age_h", "before_anchor_h", "my_order", "same_location",
    "location_visits", "location_favorites", "location_contacts", "location_share",
    "user_items", "user_contacts", "user_favorites", "anchor_views", "anchor_favorite",
    "anchor_contact", "anchor_age_h", "anchor_audience", "source_score",
]
COLLABORATIVE = [
    "cross_view", "cross_contact", "cross_favorite", "cross_recent",
    "cross_close", "cross_similarity", "cross_contact_norm", "cross_favorite_norm",
    "cross_rank", "nearby_rank", "recent_match", "recent_contact", "recent_similarity",
    "fresh_rank", "demand_rank", "local_supply", "market_size", "market_views",
    "location_activity", "relative_age", "relative_views", "recent_seen",
]
CORE = BASE + COLLABORATIVE + SESSION_FEATURES + CONTEXT
FEATURES = CORE + TRANSFER_FEATURES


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
    contacts = by_action[2]
    day_views, _, day_msg = recent[24].T
    conversion = (contacts + .4) / (audience + 15)
    day_conversion = (day_msg + .25) / (day_views + 10)
    trend = (recent[6][:, 0] + 1) / (recent[72][:, 0] + 5)
    # Эта эвристика нужна для отбора. Финальные оценки вычисляют нейросети.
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
        self.likes = matrix((self.fav > 0) * np.exp2(-self.age / 168))
        self.likes.eliminate_zeros()
        self.recent = matrix(np.exp2(-self.age / 18) * strength)
        self.recent.data[self.recent.data < .08] = 0
        self.recent.eliminate_zeros()
        self.audience = self.stats[:, 0]
        self.supply = np.unique(locations, return_inverse=True, return_counts=True)
        self.demand_rank = np.empty(len(ids), dtype=np.int32)
        self.demand_rank[self.popular] = np.arange(len(ids))
        self.market_views = self.views.sum()
        self.profile = matrix(strength * np.exp2(-self.age / 36) / self.norm[self.items])
        self.profile.data[self.profile.data < .015] = 0
        self.profile.eliminate_zeros()
        self.sessions = SessionGraph(self, events)
        self.peer = peer_stats(self)
        self.total_audience = self.audience.sum()
        self.rates = (self.stats[:, 4:6].sum(axis=0) + 1) / (self.total_audience + 10)
        # Недавние поступления с признаками спроса, включая небольшие аудитории.
        freshness = (self.demand + 2.5 * (self.stats[:, 1] < 12)
                     + 5 * self.stats[:, 22] + 3 * self.stats[:, 21])
        self.trending, self.local_trends = popular_pools(locations, freshness, ids)

    def overlaps(self, rows, anchors, neighbors):
        """Считаем только строки нужных запросов, без полной матрицы item × item."""
        direct = self.inverse[anchors]
        shared = (self.profile[rows.clip(min=0)] @ self.inverse).tocsr()
        # Собственные действия хранятся в отдельных признаках.
        recent = (self.recent[rows.clip(min=0)] @ self.inverse).tocsr()
        for matrix in [direct, shared, recent]:
            owners = np.repeat(rows, np.diff(matrix.indptr))
            matrix.data[matrix.indices == owners] = 0
            matrix.eliminate_zeros()
        # Близкие пользователи во всех регионах и отдельный граф недавних интересов.
        return (direct @ self.graph, shared @ self.graph, shared @ self.contacts,
                neighbors @ self.graph, neighbors @ self.contacts, neighbors @ self.likes,
                neighbors @ self.recent, neighbors.power(2) @ self.graph,
                recent @ self.graph, recent @ self.contacts,
                *self.sessions.neighbors(rows, anchors))

    def batch(self, users, anchors, anchor_hours, neighbors, cutoff):
        rows = np.searchsorted(self.users, users)
        known = (rows < len(self.users)) & (self.users[rows.clip(max=len(self.users)-1)] == users)
        user_knn = neighbors.for_group(users, self.users)
        matrices = self.overlaps(np.where(known, rows, -1), anchors, user_knn)
        for j, (row, anchor, hours) in enumerate(zip(rows, anchors, anchor_hours)):
            edges = []
            for matrix in matrices:
                s = slice(*matrix.indptr[j:j + 2])
                edges.append((matrix.indices[s], matrix.data[s]))
            if not known[j]:
                # Новый покупатель получает соседей anchor, без чужого профиля.
                for k in [1, 2, 8, 9]:
                    edges[k] = (np.empty(0, int), np.empty(0))
            ids, features = self.candidates(row if known[j] else None, anchor, hours, edges)
            context = neighbors.timeline.describe(users[j], cutoff, ids)
            yield ids, np.column_stack([features, context])

    def candidates(self, row, anchor, hours, edges):
        section = slice(0, 0) if row is None else slice(*self.ptr[row:row + 2])
        mine = self.items[section]
        blocked = mine[self.msg[section] > 0]
        location = self.locations[anchor]
        pool = np.unique(np.concatenate([
            self.popular[:WIDTH + len(blocked) + 1], self.local[location], mine,
            self.trending[:300], self.local_trends[location],
            *[indices for indices, _ in edges],
        ]))
        pool = pool[(pool != anchor) & ~np.isin(pool, blocked)]
        if not len(pool):
            return self.ids[pool], np.empty((0, len(CORE) - len(CONTEXT)), np.float32)
        edge = np.zeros((len(pool), len(edges)), np.float32)
        for k, (indices, values) in enumerate(edges):
            positions = np.searchsorted(pool, indices)
            valid = pool[positions.clip(max=len(pool)-1)] == indices
            edge[positions[valid], k] = values[valid]
        graph = np.zeros((len(pool), 5), np.float32)
        graph[:, :3] = edge[:, :3]
        graph[:, 3] = graph[:, 0] / self.norm[pool] / self.norm[anchor]
        graph[:, 4] = graph[:, 1] / self.norm[pool]
        locs = self.locations[pool]
        personal = np.isin(pool, mine)
        same = locs == location
        score = (self.demand[pool] + 2 * same + 15 * personal
                 + 2 * np.log1p(graph[:, 0]) + 3 * np.log1p(graph[:, 1])
                 + 3 * np.log1p(graph[:, 2]) + 5 * graph[:, 3] + 4 * graph[:, 4])
        # Понижаем вес хитов, которые часто совпадают даже у случайных покупателей.
        denom = (self.audience[pool] + 4) ** .55
        cross = (edge[:, 3] + .6 * edge[:, 4] + .25 * edge[:, 5]
                 + .12 * edge[:, 6] + 4 * edge[:, 7]) / denom
        broad = (graph[:, 1] + .25 * graph[:, 2]) / denom
        fresh = (edge[:, 8] + .25 * edge[:, 9]) / denom
        def rank(signal):
            # Равные сигналы получают один ранг, нулевые совпадения — отдельное значение.
            return np.where(signal > 0, np.searchsorted(np.sort(-signal), -signal), 10000)
        cr, br, fr = map(rank, (cross, broad, fresh))
        priority = (12 / (cr + 8) + 10 / (br + 8) + 6 / (fr + 8)
                    + 2 / (self.demand_rank[pool] + 12) + .012 * score
                    + .15 * same + 1.5 * personal / (1 + self.age_for(mine, section, pool) / 72))
        session = (edge[:, 10] + .25 * edge[:, 11]) / denom
        extended = (edge[:, 14] + .25 * edge[:, 15]) / denom
        focused = edge[:, 13] / denom
        sr, er, ir = map(rank, (session, extended, focused))
        priority += (6 / (sr + 8) + 5 / (er + 8) + 4 / (ir + 8)
                     + .04 * (self.stats[pool, 1] < 12) + .5 * personal)
        best = np.lexsort((self.ids[pool], -priority))[:WIDTH]
        chosen = pool[best]
        features = self.describe(section, anchor, hours, chosen, score[best])
        ev = edge[best]
        count = self.supply[2][self.supply[1][chosen]]
        extra = np.column_stack([
            ev[:, 3:8], cross[best], ev[:, 4] / denom[best], ev[:, 5] / denom[best],
            cr[best], br[best], ev[:, 8:10], fresh[best], fr[best], self.demand_rank[chosen],
            count, np.full(len(best), len(self.ids)), np.full(len(best), self.market_views),
            features[:, 9] / np.sqrt(count), self.stats[chosen, 1] / (self.stats[anchor, 1] + 1),
            self.audience[chosen] / (self.audience[anchor] + 1),
            features[:, 1] / (features[:, 3] + 1),
        ])
        stats = self.stats[chosen]
        viewer_count = stats[:, 0]
        def lift(j):
            prior = self.rates[j-4]
            return (stats[:, j] / prior + 5) / (viewer_count + 5)
        paths = np.column_stack([
            ev[:, 10:], sr[best], er[best], ir[best], session[best], focused[best],
            extended[best], self.peer[chosen], stats[:, 1] - hours, stats[:, 1] < hours,
            (features[:, 9] + 1) * len(self.ids) / ((features[:, 13] + 5) * count),
            viewer_count * len(self.ids) / (self.total_audience + 1),
            lift(4), lift(5), (stats[:, 5] + .1) / (viewer_count + 3),
            (stats[:, 12] + .25) / (stats[:, 18] + 1),
        ])
        x = np.column_stack([stats, graph[best], features, extra, paths]).astype(np.float32)
        return self.ids[chosen], x

    def age_for(self, mine, section, pool):
        age = np.zeros(len(pool))
        if len(mine):
            age = self.age[section][np.searchsorted(mine, pool).clip(max=len(mine)-1)]
        return age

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
