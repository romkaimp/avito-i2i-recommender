"""Обучение с нуля, от файлов Parquet до модели и отчёта."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .data import DAY_US, HOUR_US, time_bounds
from .examples import make_fold
from .learning import learn
from .store import prepare


def train(data: Path, output: Path, cutoff: int, days: int, iterations: int,
          device: str, workers: int) -> dict:
    first, last = time_bounds(data / "history.parquet")
    if days < 3 or first > cutoff - days * DAY_US - 6 * HOUR_US:
        raise ValueError("Need at least 3 complete label days plus prior history")
    if last < cutoff - 60_000_000:
        raise ValueError("Check cutoff: missing events at the end of the label period")
    if iterations <= 0:
        raise ValueError("Iterations must be positive")

    prepare(data, output / "index", cutoff)
    # Разные дни независимы. После закрытия процессов запускается один CatBoost.
    with ProcessPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(make_fold, data, output, day, cutoff)
                 for day in range(1, days + 1)]
        for task in tasks:
            task.result()
    return learn(output, days, device, iterations)
