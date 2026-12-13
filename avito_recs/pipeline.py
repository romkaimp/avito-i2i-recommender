"""Обучение с нуля, от файлов Parquet до модели и отчёта."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .data import DAY_US, HOUR_US, time_bounds
from .examples import make_fold
from .store import prepare
from .transfer import Transfer


def train(data: Path, output: Path, cutoff: int, days: int,
          device: str, workers: int) -> dict:
    first, last = time_bounds(data / "history.parquet")
    if days < 3 or first > cutoff - days * DAY_US - 6 * HOUR_US:
        raise ValueError("Need at least 3 complete label days plus prior history")
    if last < cutoff - 60_000_000:
        raise ValueError("Check cutoff: missing events at the end of the label period")

    prepare(data, output / "index", cutoff)
    # Импортируем PyTorch только в основном процессе после подготовки срезов.
    with ProcessPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(make_fold, data, output, day, cutoff)
                 for day in range(1, days + 1)]
        for task in tasks:
            task.result()
    from .learning import learn
    Transfer(output / "index", cutoff).save(output / "graph")
    return learn(output, days, device)
