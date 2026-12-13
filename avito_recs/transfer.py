"""Перенос интересов между рынками по предпочтениям аудитории объявления."""

import json

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from avito_recs.data import DAY_US
from avito_recs.sessions import strongest
from avito_recs.timeline import Timeline

GEO = [
    "city_mass",
    "city_share",
    "city_recent",
    "city_favorites",
    "city_contacts",
    "city_contacts_share",
    "city_last",
    "city_first",
    "city_top",
    "city_last_match",
    "top_city_mass",
    "top_city_share",
    "contact_mass",
    "cities_seen",
    "city_contact_rate",
]
WITNESS = [
    "path_sum",
    "path_max",
    "path_squared",
    "path_like",
    "path_message",
    "path_recent",
    "path_support",
    "path_share",
    "path_focus",
    "focus_max",
    "focus_message",
    "focus_like",
    "focus_recent",
    "focus_support",
    "via_community",
    "via_max",
    "via_contact",
    "via_fav",
    "via_recent",
    "via_support",
    "via_ratio",
    "via_direct",
    "via_focus",
    "viewer_breadth",
    "viewer_contact_rate",
    "weighted_contact_rate",
    "day_match",
    "day_support",
    "day_indirect",
    "community_relative",
    "strong_match",
    "agreement",
    "support_lift",
    "concentration",
]
NAMES = GEO + WITNESS


def prepare_transfer(folder):
    """Связываем плотные индексы истории с локациями из каталога."""
    t = Timeline(folder)
    codes = np.load(folder / "item_codes.npy", mmap_mode="r")
    unique = np.empty(int(codes.max()) + 1, np.int32)
    unique[codes] = t.items
    catalog = pl.read_parquet(folder / "catalog.parquet", columns=["item_id", "location_id"]).sort(
        "item_id"
    )
    _, idx = np.unique(catalog["location_id"].to_numpy(), return_inverse=True)
    ids = catalog["item_id"].to_numpy()
    n = len(ids)
    pos = np.searchsorted(ids, unique[1:]).clip(max=n - 1)
    mapping = np.where(ids[pos] == unique[1:], pos, n)
    city_ids = np.r_[idx.astype(np.int32) + 1, np.int32(0)]
    ordered = np.zeros(n + 1, np.int32)
    keep = mapping < n
    ordered[mapping[keep]] = np.flatnonzero(keep) + 1
    for name, v in {
        "lookup": ids,
        "city_ids": city_ids,
        "by_code": np.r_[0, city_ids[mapping]].astype(np.int32),
        "ordered": ordered,
    }.items():
        np.save(folder / f"{name}.npy", v)


GRAPH_ARRAYS = (
    "audience",
    "count",
    "messages",
    "action",
    "recent",
    "ptr",
    "viewer",
    "when",
    "signal",
)


class Transfer:
    """Разреженный граф за 12 дней. Для теста все процессы читают общий снимок."""

    def __init__(self, folder, cutoff, cache=None):
        self.time = Timeline(folder)
        self.cutoff = cutoff
        self.codes = np.load(folder / "item_codes.npy", mmap_mode="r")
        for name in ("lookup", "city_ids", "by_code", "ordered"):
            setattr(self, name, np.load(folder / f"{name}.npy", mmap_mode="r"))
        if cache is None:
            self.build()
        else:
            self.load(cache)

    def save(self, folder):
        folder.mkdir(exist_ok=True, parents=True)
        for name in ("graph", "inverse"):
            matrix = getattr(self, name)
            for part in ("data", "indices", "indptr"):
                np.save(folder / f"{name}_{part}.npy", getattr(matrix, part))
        for name in GRAPH_ARRAYS:
            np.save(folder / f"{name}.npy", getattr(self, name))
        (folder / "snapshot.json").write_text(json.dumps({"cutoff": self.cutoff}))

    def load(self, folder):
        if json.loads((folder / "snapshot.json").read_text())["cutoff"] != self.cutoff:
            raise ValueError("Transfer graph and feature cutoff differ")

        def read(name):
            return np.load(folder / f"{name}.npy", mmap_mode="r")

        for name in GRAPH_ARRAYS:
            setattr(self, name, read(name))
        shape = (len(self.count), len(self.audience))
        for name, dims in (("graph", shape), ("inverse", shape[::-1])):
            parts = tuple(read(f"{name}_{part}") for part in ("data", "indices", "indptr"))
            setattr(self, name, csr_matrix(parts, shape=dims))

    def build(self):
        t = self.time
        valid = (t.time < self.cutoff) & (t.time >= self.cutoff - 12 * DAY_US)
        ptr = np.r_[
            np.int32(0),
            np.add.reduceat(valid, t.bounds[:-1], dtype=np.int32).cumsum(dtype=np.int32),
        ]
        cols = self.codes[valid]
        kind = t.kind[valid]
        age = ((self.cutoff - t.time[valid]) / DAY_US).astype(np.float32)
        del valid
        # В каждой строке объединяем повторные действия с одним объявлением.
        shape = len(t.buyers), len(self.by_code)
        if not len(cols):
            self.graph = csr_matrix(shape, dtype=np.float32)
            self.inverse = self.graph.T.tocsr()
            self.count = np.zeros(shape[0], np.int32)
            self.messages = np.zeros(shape[0], np.float32)
            self.audience = np.zeros(shape[1], np.float32)
            self.ptr = np.zeros(shape[1] + 1, np.int32)
            self.action = self.signal = kind
            self.when = self.recent = age
            self.viewer = cols
            return
        seq = csr_matrix(
            (np.arange(len(cols), dtype=np.int32), cols.copy(), ptr.copy()), shape=shape
        )
        seq.sort_indices()
        ix = seq.data
        mark = np.r_[True, seq.indices[1:] != seq.indices[:-1]]
        mark[ptr[:-1][np.diff(ptr) > 0]] = True
        counts = np.add.reduceat(np.r_[mark, False], ptr[:-1], dtype=np.int32)
        counts[ptr[1:] == ptr[:-1]] = 0
        end = np.r_[np.int32(0), counts.cumsum(dtype=np.int32)]
        items = seq.indices[mark]
        start = np.flatnonzero(mark)
        del mark
        recent = np.minimum.reduceat(age[ix], start)
        action = np.maximum.reduceat(kind[ix], start)
        total = np.add.reduceat(
            (np.array([1.0, 2.0, 4.0], np.float32)[kind] * np.exp2(-age / 4))[ix], start
        )
        del age, kind, seq, ix, cols, ptr
        users = np.repeat(np.arange(shape[0], dtype=np.int32), counts)
        size = np.bincount(items, minlength=shape[1]).astype(np.float32)
        affinity = np.log1p(total) * (size[items] + 2) ** (-0.32)
        self.graph = csr_matrix((affinity, items, end), shape=shape)
        norm = np.sqrt(np.asarray(self.graph.power(2).sum(axis=1)).ravel() + 0.20)
        self.graph.data /= norm[users]
        self.inverse = self.graph.T.tocsr()
        self.count = counts
        self.audience = size
        self.messages = np.bincount(users[action == 2], minlength=shape[0]).astype(np.float32)
        self.recent = recent
        self.action = action
        # Учитываем до 32 последних покупателей каждого объявления.
        order = np.argsort(recent, kind="stable")
        order = order[np.argsort(items[order], kind="stable")]
        self.ptr = np.r_[np.int32(0), size.astype(np.int32).cumsum(dtype=np.int32)]
        self.viewer = users[order]
        self.when = recent[order]
        self.signal = action[order]

    def affinity(self, rows):
        direct = self.graph[rows]

        def project(mat):
            s = (mat @ self.inverse).tocsr()
            rr = np.repeat(rows, np.diff(s.indptr))
            s.data[rr == s.indices] = 0
            s.eliminate_zeros()
            return s

        local = project(direct)
        # Вторая оценка сходства делает акцент на избранном, контактах и свежих просмотрах.
        focused = direct.copy()
        ix = np.arange(direct.nnz) + np.repeat(
            self.graph.indptr[rows] - direct.indptr[:-1], np.diff(direct.indptr)
        )
        a = self.action[ix]
        age = self.recent[ix]
        focused.data *= np.where(
            a == 2, 4.0, np.where(a == 1, 2.0, 0.60 * np.exp2(-age / 0.5))
        ).astype(np.float32)
        focused.data[focused.data < 0.001] = 0
        focused.eliminate_zeros()
        intent = project(focused)
        # У 60 похожих покупателей берём до 96 сильных общих интересов,
        # которых ещё нет в собственном профиле. Через эти интересы можно
        # связать покупателя со зрителем без прямых совпадений в истории.
        first = strongest(local.copy(), 60)
        first.data **= 2
        bridge = first @ self.graph
        bridge = bridge - bridge.multiply(direct.sign())
        bridge = strongest(bridge.tocsr(), 96)
        continuation = project(bridge)
        return local, intent, continuation

    def geography(self, row, places):
        """История локаций покупателя по всем доступным категориям и регионам."""
        t = self.time
        a, b = t.bounds[row : row + 2]
        b = a + np.searchsorted(t.time[a:b], self.cutoff)
        segment = slice(a, b)
        loc = self.by_code[self.codes[segment]]
        keep = loc > 0
        if not keep.any():
            return np.zeros((len(places), len(GEO)), np.float32)
        loc = loc[keep]
        age = ((self.cutoff - t.time[segment][keep]) / DAY_US).astype(np.float32)
        kind = t.kind[segment][keep]
        n = int(max(loc.max(), places.max(initial=0))) + 1

        def total(w):
            return np.bincount(loc, weights=w, minlength=n)

        weight = np.exp2(-age / 4)
        mass = total(weight * np.array([1, 3, 6])[kind])
        msg = total((kind == 2) * weight)
        fav = total((kind == 1) * weight)
        latest = np.full(n, 45.0)
        np.minimum.at(latest, loc, age)
        oldest = np.zeros(n)
        np.maximum.at(oldest, loc, age)
        interest = mass[places]
        different = np.count_nonzero(mass)
        return np.column_stack(
            [
                interest,
                interest / (mass.sum() + 1),
                total(np.exp2(-age / 0.25))[places],
                fav[places],
                msg[places],
                msg[places] / (msg.sum() + 0.1),
                latest[places],
                oldest[places],
                interest / mass.max(),
                places == loc[-1],
                np.full(len(places), mass.max()),
                np.full(len(places), mass.max() / (mass.sum() + 1)),
                np.full(len(places), msg.sum()),
                np.full(len(places), different),
                (msg[places] + 0.1) / (interest + 3),
            ]
        ).astype(np.float32)

    def describe(self, buyers, candidate_ids, sizes):
        # Для каждого уникального покупателя в батче строим три профиля.
        if not self.graph.nnz or not len(candidate_ids):
            return np.zeros((len(candidate_ids), len(NAMES)), np.float32)
        unique, inverse = np.unique(buyers, return_inverse=True)
        rows = np.searchsorted(self.time.buyers, unique)
        known = (rows < len(self.time.buyers)) & (
            self.time.buyers[rows.clip(max=len(self.time.buyers) - 1)] == unique
        )
        rows = rows.clip(max=len(self.time.buyers) - 1)
        pos = np.searchsorted(self.lookup, candidate_ids)
        if np.any(pos == len(self.lookup)) or np.any(self.lookup[pos] != candidate_ids):
            raise ValueError("Expected candidates from the active catalog")
        loc = self.city_ids[pos]
        codes = self.ordered[pos]
        ends = np.r_[0, np.cumsum(sizes)]
        out = np.zeros((len(pos), len(NAMES)), np.float32)
        work = np.zeros((3, len(self.time.buyers)), np.float32)
        for begin in range(0, len(rows), 192):
            mats = self.affinity(rows[begin : begin + 192])
            take = np.flatnonzero((inverse >= begin) & (inverse < begin + 192) & known[inverse])
            for i in take:
                s = slice(*ends[i : i + 2])
                if not sizes[i]:
                    continue
                row = rows[inverse[i]]
                out[s, : len(GEO)] = self.geography(row, loc[s])
                j = inverse[i] - begin
                used = []
                for k, m in enumerate(mats):
                    sl = slice(*m.indptr[j : j + 2])
                    used.append(m.indices[sl])
                    work[k, used[-1]] = m.data[sl]
                out[s, len(GEO) :] = self.edges(codes[s], work, row)
                for k, positions in enumerate(used):
                    work[k, positions] = 0
        return out

    def edges(self, items, work, row):
        """Суммы, максимумы и доли похожих зрителей в аудитории кандидата."""
        n = len(items)
        count = self.audience[items].astype(np.int32).clip(max=32)
        bucket = np.repeat(np.arange(n), count)
        ptr = np.r_[0, count.cumsum()]
        ix = np.arange(len(bucket)) + np.repeat(self.ptr[items] - ptr[:-1], count)
        v = self.viewer[ix]
        age = self.when[ix]
        k = self.signal[ix]
        base, focus, via = work[:, v]
        weight = np.exp2(-age / 2)
        recent = age <= 1
        msg = k == 2
        like = k == 1

        def total(z):
            return np.bincount(bucket, weights=z, minlength=n)

        def peak(z):
            return np.maximum.reduceat(np.r_[z, 0], ptr[:-1]) * (count > 0)

        support = total(base > 0)
        direct = total(base)
        ext = total(via)
        audience = total(v != row).clip(min=1)
        activity = self.count[v]
        propensity = (self.messages[v] + 0.4) / (activity + 10)
        return np.column_stack(
            [
                direct,
                peak(base),
                total(base**2),
                total(base * like),
                total(base * msg),
                total(base * weight),
                support,
                support / audience,
                total(focus),
                peak(focus),
                total(focus * msg),
                total(focus * like),
                total(focus * weight),
                total(focus > 0),
                ext,
                peak(via),
                total(via * msg),
                total(via * like),
                total(via * weight),
                total(via > 0),
                ext / (direct + 0.005),
                total(via * base),
                total(focus * via),
                total((v != row) * np.log1p(activity)) / audience,
                total((v != row) * propensity) / audience,
                total(base * propensity) / (direct + 0.002),
                total(base * recent),
                total((base > 0) & recent),
                total((via > 0) & recent),
                ext / np.sqrt(audience),
                total(base / np.sqrt(1 + activity)),
                total(base * focus),
                direct / np.sqrt(audience),
                peak(base) / (direct + 0.002),
            ]
        ).astype(np.float32)
