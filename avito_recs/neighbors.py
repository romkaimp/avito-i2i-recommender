"""Соседи покупателя по общим интересам во всех регионах."""

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .data import DAY_US
from .timeline import Timeline


def find_neighbors(folder: Path, buyers, cutoff, width=400):
    """Возвращает до width похожих покупателей для каждого уникального запроса.

    Кандидатам пока не приписывается регион. Во время поиска соседей учитываем
    редкость просмотренных объявлений, давность и действия сильнее просмотра.
    """
    timeline = Timeline(folder)
    codes = np.load(folder / "item_codes.npy", mmap_mode="r")
    buyers = np.unique(buyers)
    rows = np.searchsorted(timeline.buyers, buyers)
    known = (rows < len(timeline.buyers)) & (timeline.buyers[rows.clip(max=len(timeline.buyers)-1)] == buyers)
    # Порядок событий у каждого покупателя сохраняется при фильтрации.
    mask = (timeline.time < cutoff) & (timeline.time >= cutoff - 12 * DAY_US)
    counts = np.add.reduceat(mask, timeline.bounds[:-1], dtype=np.int32)
    ptr = np.r_[0, counts.cumsum(dtype=np.int32)]
    age = ((cutoff - timeline.time[mask]) / DAY_US).astype(np.float32)
    weights = np.array([1., 2.6, 3.5], np.float32)[timeline.kind[mask]]
    weights *= np.exp2(-age / 5)
    mat = csr_matrix((weights, codes[mask], ptr),
                     shape=(len(timeline.buyers), int(codes.max()) + 1))
    del weights, mask, age
    mat.sum_duplicates()
    np.log1p(mat.data, out=mat.data)
    # Нормируем активность и понижаем вклад объявлений с большой аудиторией.
    audience = np.bincount(mat.indices, minlength=mat.shape[1]).astype(np.float32)
    mat.data *= ((audience + 4) ** (-.25))[mat.indices]
    norm = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel() + .4)
    mat.data /= np.repeat(norm, np.diff(mat.indptr))
    inverse = mat.T.tocsr()
    indices = np.full((len(rows), width), -1, np.int32)
    similarity = np.zeros_like(indices, dtype=np.float32)
    for begin in range(0, len(rows), 256):
        subset = rows[begin:begin + 256].clip(max=mat.shape[0]-1)
        overlap = mat[subset] @ inverse
        for j, me in enumerate(subset):
            if not known[begin + j]:
                continue
            s = slice(*overlap.indptr[j:j + 2])
            ids, scores = overlap.indices[s], overlap.data[s]
            scores[ids == me] = 0
            take = np.flatnonzero(scores > 0)
            if len(take) > width:
                take = take[np.argpartition(-scores[take], width - 1)[:width]]
            indices[begin + j, :len(take)] = ids[take]
            similarity[begin + j, :len(take)] = scores[take]
    return buyers, indices, similarity


class Neighbors:
    def __init__(self, folder, arrays):
        self.timeline = Timeline(folder)
        self.buyers, self.indices, self.similarity = arrays

    def for_group(self, buyers, group_users):
        """Переносим веса ближайших соседей на пользователей нужного рынка."""
        rows = np.searchsorted(self.buyers, buyers)
        neighbors = self.indices[rows]
        ids = self.timeline.buyers[neighbors]
        pos = np.searchsorted(group_users, ids)
        valid = (neighbors >= 0) & (pos < len(group_users))
        valid &= group_users[pos.clip(max=len(group_users)-1)] == ids
        ptr = np.r_[0, valid.sum(axis=1).cumsum()]
        return csr_matrix((self.similarity[rows][valid], pos[valid], ptr),
                          shape=(len(rows), len(group_users)))
