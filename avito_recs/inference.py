"""Пакетный инференс. Каждая группа обрабатывается одним процессом."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from .examples import batches
from .retrieval import FEATURES
from .neighbors import Neighbors, find_neighbors
from .store import Store


def predict_part(model_dir, requests, batch_size, arrays=None):
    index = Store(model_dir / "index")
    neighbors = Neighbors(index.folder, arrays) if arrays is not None else None
    selected = json.loads((model_dir / "ranking.json").read_text())["selected"]
    if selected == "neural":
        import torch
        from .neural import load_ensemble, ensemble_scores
        torch.set_num_threads(3)
        models = load_ensemble(model_dir, "cuda" if torch.cuda.is_available() else "cpu")
    else:
        from .learning import load_models, scores
        selected, models = load_models(model_dir)
        schema = next(iter(models.values())).feature_names_
        columns = [FEATURES.index(name) for name in schema] if schema[0] in FEATURES else slice(None)
    answers = {}
    for positions, candidates in batches(index, requests, index.snapshot["cutoff"], batch_size, neighbors):
        sizes = np.array([len(items) for items, x in candidates])
        if not sizes.sum():
            continue
        features = np.concatenate([x for items, x in candidates])
        if selected == "neural":
            pred = ensemble_scores(models, features, sizes)
        else:
            pred = scores(models, features[:, columns], sizes)[selected]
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
        # Матрица всей истории строится один раз до запуска рабочих процессов.
        folder = model_dir / "index"
        cutoff = json.loads((folder / "snapshot.json").read_text())["cutoff"]
        buyers, ids, scores_knn = find_neighbors(folder, requests["user_id"].to_numpy(), cutoff)
        lookup = pl.read_parquet(folder / "catalog.parquet", columns=["item_id", "group"])
        assigned = requests.join(lookup, left_on="anchor_item_id", right_on="item_id")
        parts = (
            assigned.with_columns((pl.col("group") % workers).alias("worker")).partition_by("worker")
        )
        answers = {}
        with ProcessPoolExecutor(max_workers=workers) as executor:
            tasks = []
            for part in parts:
                rows = np.searchsorted(buyers, np.unique(part["user_id"].to_numpy()))
                arrays = buyers[rows], ids[rows], scores_knn[rows]
                tasks.append(executor.submit(predict_part, model_dir, part, batch_size, arrays))
            for task in tasks:
                answers.update(task.result())
                print(f"Predicted {len(answers)} / {len(requests)}", flush=True)
    result = write_csv(requests, answers, output)
    result["elapsed_seconds"] = round(perf_counter() - start, 1)
    output.with_suffix(".report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
