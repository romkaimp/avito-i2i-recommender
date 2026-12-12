"""Пакетный инференс на CPU. Каждая группа обрабатывается одним процессом."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from .examples import batches
from .learning import load_models, scores
from .store import Store


def predict_part(model_dir, requests, batch_size):
    index = Store(model_dir / "index")
    selected, models = load_models(model_dir)
    answers = {}
    for positions, candidates in batches(index, requests, index.snapshot["cutoff"], batch_size):
        sizes = np.array([len(items) for items, x in candidates])
        if not sizes.sum():
            continue
        features = np.concatenate([x for items, x in candidates])
        pred = scores(models, features, sizes)[selected]
        offset = 0
        for q, (items, _) in zip(positions, candidates):
            order = np.argsort(-pred[offset:offset + len(items)], kind="stable")[:10]
            answers[requests["request_id"][q]] = " ".join(map(str, items[order]))
            offset += len(items)
    return answers


def write_csv(requests, answers, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".csv.tmp")
    short = 0
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("request_id", "item_ids"))
        for request in requests["request_id"]:
            ids = answers.get(request, "")
            short += len(ids.split()) < 10
            writer.writerow((request, ids))
    tmp.replace(output)
    return {"rows": len(requests), "short": short, "bytes": output.stat().st_size}


def predict(model_dir: Path, requests_path: Path, output: Path, workers=1, batch_size=512):
    start = perf_counter()
    requests = pl.read_parquet(requests_path)
    if requests["request_id"].n_unique() != len(requests):
        raise ValueError("Duplicate request IDs")
    if workers == 1:
        answers = predict_part(model_dir, requests, batch_size)
    else:
        lookup = pl.read_parquet(model_dir / "index/catalog.parquet", columns=["item_id", "group"])
        assigned = requests.join(lookup, left_on="anchor_item_id", right_on="item_id")
        parts = (
            assigned.with_columns((pl.col("group") % workers).alias("worker")).partition_by("worker")
        )
        answers = {}
        with ProcessPoolExecutor(max_workers=workers) as executor:
            tasks = [executor.submit(predict_part, model_dir, p, batch_size) for p in parts]
            for task in tasks:
                answers.update(task.result())
                print(f"Predicted {len(answers)} / {len(requests)}", flush=True)
    result = write_csv(requests, answers, output)
    result["elapsed_seconds"] = round(perf_counter() - start, 1)
    output.with_suffix(".report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
