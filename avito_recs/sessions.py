"""Перенос интереса через короткие сессии покупателей и общие объявления."""

import numpy as np
from scipy.sparse import csr_matrix


SESSION_FEATURES = [
    "session_support", "session_contact", "anchor_session", "session_intent",
    "second_hop", "second_contact", "session_rank", "second_rank",
    "intent_rank", "relative_support", "relative_intent", "relative_second",
    "peer_activity", "peer_contacts", "peer_conversion", "peer_likes",
    "repeat_audience", "active_6h", "active_72h", "recent_share",
    "age_at_anchor", "after_anchor", "local_interest", "audience_lift",
    "favorite_lift", "contact_lift", "contacts_per_viewer", "daily_surprise",
]


def strongest(matrix, limit):
    """Ограничиваем число промежуточных вершин перед следующим шагом."""
    for j in range(matrix.shape[0]):
        values = matrix.data[slice(*matrix.indptr[j:j+2])]
        if len(values) > limit:
            values[np.argpartition(-values, limit)[limit:]] = 0
    matrix.eliminate_zeros()
    return matrix


class SessionGraph:
    def __init__(self, group, events):
        users, items, age, kind = events
        n = len(group.ids)
        # Для каждого пользователя отделяем периоды бездействия длиннее 20 минут.
        # Порядок нужен только для разбиения. Все события строго до границы.
        order = np.lexsort((-age, users))
        customer = users[order]
        times = age[order]
        starts = np.r_[True, (customer[1:] != customer[:-1]) | (np.diff(times) < -1/3)]
        session = np.cumsum(starts, dtype=np.int32) - 1
        self.owners = np.searchsorted(group.users, customer[starts])
        indices = items[order]
        weights = np.array([1, 2, 3], np.float32)[kind[order]]
        shape = (len(self.owners), n)
        graph = csr_matrix((weights, (session, indices)), shape=shape)
        graph.sum_duplicates()
        np.log1p(graph.data, out=graph.data)
        size = np.diff(graph.indptr)
        scale = (np.exp2(-times[starts] / 240) / np.sqrt(2 + size)).astype(np.float32)
        scale[(size < 2) | (size > 120)] = 0
        graph.data *= np.repeat(scale, size)
        graph.eliminate_zeros()
        self.graph = graph
        self.inverse = graph.T.tocsr()
        self.norm = ((group.audience + 3) ** -.5).astype(np.float32)
        strong = weights > 1
        self.intent = csr_matrix(
            (weights[strong] * scale[session[strong]], (session[strong], indices[strong])),
            shape=shape,
        )
        self.intent.eliminate_zeros()
        # Два профиля для стартовых вершин. Один отражает текущий поиск,
        # второй учитывает только сообщения и добавления в избранное.
        profile = group.recent.copy()
        profile.data *= self.norm[profile.indices]
        self.profile = profile
        self.focus = group.contacts + .6 * group.likes
        self.focus.data *= self.norm[self.focus.indices]

    def neighbors(self, rows, anchors):
        def match(source):
            sessions = (source @ self.inverse).tocsr()
            owner = np.repeat(rows, np.diff(sessions.indptr))
            sessions.data[(self.owners[sessions.indices] == owner) | (owner < 0)] = 0
            sessions.eliminate_zeros()
            return sessions

        direct = self.inverse[anchors]
        owner = np.repeat(rows, np.diff(direct.indptr))
        direct.data[self.owners[direct.indices] == owner] = 0
        direct.eliminate_zeros()
        profile = match(self.profile[rows.clip(min=0)])
        focus = match(self.focus[rows.clip(min=0)])
        support = profile @ self.graph
        # Выходим за пределы непосредственных соседей через 48 сильных связей.
        bridge = support.copy()
        bridge.data *= self.norm[bridge.indices] ** 2
        extended = strongest(match(strongest(bridge, 48)), 600)
        return (support, profile @ self.intent, direct @ self.graph, focus @ self.graph,
                extended @ self.graph, extended @ self.intent)


def peer_stats(group):
    """Как часто аудитория конкретного объявления обычно пишет другим."""
    sizes = np.diff(group.ptr)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    items = group.items
    audience = group.audience
    contacts = np.add.reduceat(group.msg, group.ptr[:-1])[owner] - group.msg
    likes = np.add.reduceat(group.fav, group.ptr[:-1])[owner] - group.fav
    breadth = sizes[owner] - 1

    def mean(values):
        return np.bincount(items, weights=values, minlength=len(audience)) / audience.clip(min=1)

    return np.column_stack([
        mean(np.log1p(breadth)), mean(np.log1p(contacts)), mean((contacts + .5) / (breadth + 10)),
        mean((likes + .5) / (breadth + 10)), mean(group.views > 1), mean(group.age <= 6),
        mean(group.age <= 72), mean(group.first <= 24),
    ]).astype(np.float32)
