"""Хронология действий покупателя во всех категориях и регионах."""

from pathlib import Path

import numpy as np
import polars as pl

from .data import TIME, history

CONTEXT = [
    "actions_1h", "actions_24h", "buyer_contacts_24h", "buyer_favorites_24h",
    "last_action_s", "last_contact_s", "all_contacts", "all_favorites",
    "views_24h_mine", "actions_since", "latest_gap_s", "max_gap_s",
    "total_gap_s", "view_bursts", "views_after_favorite", "first_view_gap_s",
    "last_gap_rank", "max_gap_rank", "contacts_since", "favorites_since",
    "sessions_seen", "seconds_from_final_view", "other_views_same_second",
    "last_favorite_rank", "relative_repeat", "views_since",
]


def prepare_timeline(data: Path, folder: Path, cutoff: int):
    """Сохраняем и снятые объявления. Они полезны для истории интересов."""
    folder.mkdir(parents=True, exist_ok=True)
    frame = (history(data / "history.parquet", cutoff)
             .select("user_id", "item_id", TIME,
                     pl.col("event_type").replace_strict(
                         {"view": 0, "favorite": 1, "first_text_message": 2},
                         return_dtype=pl.Int8).alias("kind"))
             .collect(engine="streaming")
             .sort("user_id", TIME, "kind", "item_id"))
    users, counts = np.unique(frame["user_id"].to_numpy(), return_counts=True)
    np.save(folder / "buyers.npy", users)
    np.save(folder / "bounds.npy", np.r_[0, counts.cumsum()])
    for col in ["item_id", TIME, "kind"]:
        np.save(folder / f"timeline_{col}.npy", frame[col].to_numpy())
    del frame
    encode_items(folder)


def encode_items(folder):
    # Плотные индексы нужны только для хранения разреженной матрицы.
    items = np.load(folder / "timeline_item_id.npy", mmap_mode="r")
    codes = pl.Series(items).rank("dense").cast(pl.Int32)
    np.save(folder / "item_codes.npy", codes.to_numpy())


class Timeline:
    def __init__(self, folder):
        self.buyers = np.load(folder / "buyers.npy", mmap_mode="r")
        self.bounds = np.load(folder / "bounds.npy", mmap_mode="r")
        self.items, self.time, self.kind = (
            np.load(folder / f"timeline_{col}.npy", mmap_mode="r")
            for col in ["item_id", TIME, "kind"]
        )

    def past(self, row, cutoff):
        first, end = self.bounds[row:row + 2]
        stop = first + np.searchsorted(self.time[first:end], cutoff)
        s = slice(first, stop)
        return self.items[s], (cutoff - self.time[s]) / 1e6, self.kind[s]

    def describe(self, buyer, cutoff, candidates):
        out = np.zeros((len(candidates), len(CONTEXT)), dtype=np.float32)
        row = np.searchsorted(self.buyers, self.buyers.dtype.type(buyer))
        if row >= len(self.buyers) or self.buyers[row] != buyer:
            return out
        items, age, kind = self.past(row, cutoff)
        if not len(items):
            return out
        views, fav, msg = kind == 0, kind == 1, kind == 2
        today = age <= 86400
        out[:, :8] = ((age <= 3600).sum(), today.sum(), (msg & today).sum(),
                      (fav & today).sum(), age[-1], age[msg].min(initial=1e9),
                      msg.sum(), fav.sum())
        if not len(candidates):
            return out
        order = np.argsort(candidates)
        pos = order[np.searchsorted(candidates[order], items).clip(max=len(order)-1)]
        match = candidates[pos] == items
        valid = match & views
        if not valid.any():
            return out

        # Следующее событие — лишь прокси времени интереса. При совпадении
        # секунд порядок неизвестен. Длинные перерывы и конец истории цензурируем.
        times = -age
        right = np.searchsorted(times, times, side="right")
        left = np.searchsorted(times, times, side="left")
        gap = np.diff(times, append=0)
        delay = age - age[right.clip(max=len(items) - 1)]
        delay[(right == len(items)) | (delay > 900)] = 0
        session = np.r_[0, (gap[:-1] > 1800).cumsum()]
        idx = np.flatnonzero(valid)
        slot = pos[valid]
        first = np.full(len(out), len(items), dtype=int)
        last = np.full(len(out), -1, dtype=int)
        np.minimum.at(first, slot, idx)
        np.maximum.at(last, slot, idx)
        seen = last >= 0
        end = last[seen]
        np.add.at(out[:, 8], slot, today[idx])
        out[seen, 9] = len(items) - right[end]
        out[seen, 10] = delay[end]
        np.maximum.at(out[:, 11], slot, delay[idx])
        np.add.at(out[:, 12], slot, delay[idx])
        np.add.at(out[:, 13], slot, np.r_[True, (np.diff(idx) > 1) | (np.diff(slot) != 0)])
        first_fav = np.full(len(out), len(items), dtype=int)
        np.minimum.at(first_fav, pos[match & fav], np.flatnonzero(match & fav))
        np.add.at(out[:, 14], slot, idx > first_fav[slot])
        out[seen, 15] = delay[first[seen]]
        for j in (10, 11):
            out[seen, j + 6] = np.searchsorted(np.sort(-out[seen, j]), -out[seen, j])
        for j, event in [(18, msg), (19, fav), (25, views)]:
            out[seen, j] = np.r_[event[::-1].cumsum()[::-1], 0][right[end]]
        unique = np.unique(session[idx] * len(out) + slot)
        out[:, 20] = np.bincount(unique % len(out), minlength=len(out))
        out[seen, 21] = age[end] - age[views].min()
        out[seen, 22] = right[end] - left[end] - 1
        out[seen, 23] = np.r_[fav[::-1].cumsum()[::-1], 0][first_fav[seen]]
        out[seen, 24] = (age[first[seen]] - age[end]) / (age[end] + 60)
        return out
