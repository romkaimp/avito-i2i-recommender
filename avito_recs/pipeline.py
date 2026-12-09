"""Обучение ранжирования, честная временная оценка и пакетный инференс."""

import csv
import gc
import json
import logging
from pathlib import Path
import time

from catboost import CatBoostRanker, Pool
import numpy as np
import polars as pl

from .data import DAY_US, future_messages, make_queries, time_bounds
from .model import FEATURES, Recommender, fit_index

LOG = logging.getLogger(__name__)


def build_dataset(model: Recommender, queries: pl.DataFrame, future: pl.DataFrame,
                  output: Path) -> dict[str, np.ndarray]:
    """Метки присваиваются ПОСЛЕ retrieval: будущие positives не добавляем в кандидаты."""
    future_by_user: dict[int, set[int]] = {}
    for user, item in future.iter_rows():
        future_by_user.setdefault(user, set()).add(item)
    features, labels, groups = [], [], []
    sizes, relevant_counts = [], []
    for q, row in enumerate(queries.iter_rows(named=True)):
        ids, x = model.candidates(row["user_id"], row["anchor_item_id"], row["anchor_view_offset_us"])
        anchor = model.item_index(row["anchor_item_id"])
        relevant = set()
        if anchor is not None:
            blocked = model.contacted(row["user_id"])
            for item in future_by_user.get(row["user_id"], set()) - blocked - {row["anchor_item_id"]}:
                idx = model.item_index(item)
                if (idx is not None and model.microcat_id[idx] == model.microcat_id[anchor]
                        and model.region_id[idx] == model.region_id[anchor]):
                    relevant.add(item)
        features.append(x)
        labels.append(np.array([int(model.item_id[i]) in relevant for i in ids], dtype=np.uint8))
        groups.append(np.full(len(ids), q, dtype=np.int32))
        sizes.append(len(ids))
        relevant_counts.append(len(relevant))
        if (q + 1) % 1000 == 0:
            LOG.info("Candidates: %d/%d queries", q + 1, queries.height)
    dataset = dict(
        x=np.concatenate(features), y=np.concatenate(labels), group=np.concatenate(groups),
        sizes=np.asarray(sizes, dtype=np.int32), relevant=np.asarray(relevant_counts, dtype=np.int32),
    )
    np.savez_compressed(output, **dataset)
    return dataset


def evaluate(dataset: dict[str, np.ndarray], scores: np.ndarray) -> dict:
    """Binary NDCG из задания: rel/log2(rank+1), Recall знаменатель = все positives."""
    discount = 1 / np.log2(np.arange(2, 12))
    ndcg, recall = [], []
    offset = 0
    for size, relevant in zip(dataset["sizes"], dataset["relevant"]):
        labels = dataset["y"][offset:offset + size]
        order = np.argsort(-scores[offset:offset + size], kind="stable")[:10]
        dcg = float((labels[order] * discount[:len(order)]).sum())
        idcg = float(discount[:min(10, relevant)].sum())
        ndcg.append(dcg / idcg if idcg else 0.)
        recall.append(float(labels.sum() / relevant) if relevant else 0.)
        offset += size
    positive = dataset["relevant"] > 0
    return {
        "queries": len(ndcg), "queries_with_targets": int(positive.sum()),
        "ndcg_at_10_all": float(np.mean(ndcg)),
        "ndcg_at_10_positive": float(np.mean(np.array(ndcg)[positive])) if positive.any() else 0.,
        "recall_at_100_all": float(np.mean(recall)),
        "recall_at_100_positive": float(np.mean(np.array(recall)[positive])) if positive.any() else 0.,
        "mean_candidates": float(np.mean(dataset["sizes"])),
    }


def train_ranker(dataset: dict[str, np.ndarray], iterations: int, seed: int,
                 threads: int) -> CatBoostRanker:
    # Для pairwise-обучения нужны запросы, где есть и positive, и negative.
    groups = dataset["group"]
    counts = np.bincount(groups, weights=dataset["y"], minlength=len(dataset["sizes"]))
    usable = (counts > 0) & (counts < dataset["sizes"])
    mask = usable[groups]
    if int(usable.sum()) < 2:
        raise ValueError("Too few training queries with retrieved positives; increase --train-queries")
    LOG.info("Training ranker: %d queries, %d rows", usable.sum(), mask.sum())
    ranker = CatBoostRanker(
        iterations=iterations, depth=6, learning_rate=.08,
        loss_function="YetiRank", random_seed=seed, thread_count=threads,
        allow_writing_files=False, verbose=50,
    )
    ranker.fit(Pool(dataset["x"][mask], dataset["y"][mask], group_id=groups[mask],
                    feature_names=FEATURES))
    return ranker


def train(data_dir: Path, output: Path, cutoff: int = 0, train_queries: int = 200_000,
          valid_queries: int = 20_000, iterations: int = 250,
          days: int = 7, max_user_items: int = 40, threads: int = 8, seed: int = 42) -> dict:
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    source = data_dir / "history.parquet"
    minimum, maximum = time_bounds(source)
    if maximum >= cutoff:
        LOG.info("Ignoring events at/after cutoff=%d", cutoff)
    if minimum > cutoff - (days + 2) * DAY_US or maximum < cutoff - 60_000_000:
        raise ValueError("Insufficient history: need full lookback and two complete 24h target windows")
    datasets = []
    folds = [("train", cutoff - 2 * DAY_US, train_queries),
             ("valid", cutoff - DAY_US, valid_queries)]
    for name, fold_cutoff, limit in folds:
        directory = output / name
        fit_index(data_dir / "catalog.parquet", source, directory,
                  fold_cutoff, days=days, max_user_items=max_user_items)
        model = Recommender(directory)
        queries = make_queries(source, fold_cutoff, limit, seed)
        queries.write_parquet(output / f"{name}_queries.parquet")
        if queries.is_empty():
            raise ValueError(f"No queries for {name} fold")
        dataset = build_dataset(model, queries, future_messages(source, fold_cutoff),
                                output / f"{name}_dataset.npz")
        datasets.append(dataset)
        del model
        gc.collect()
    ranker = train_ranker(datasets[0], iterations, seed, threads)
    validation_scores = ranker.predict(datasets[1]["x"], thread_count=threads)
    baseline = evaluate(datasets[1], Recommender.baseline_scores(datasets[1]["x"]))
    ranked = evaluate(datasets[1], validation_scores)
    mode = "ranker" if ranked["ndcg_at_10_all"] >= baseline["ndcg_at_10_all"] else "baseline"
    LOG.info("Validation baseline: %s", baseline)
    LOG.info("Validation ranker: %s; selected=%s", ranked, mode)
    # После измерения качества разрешено доучиться на обоих прошлых окнах.
    combined = {key: np.concatenate([datasets[0][key], datasets[1][key]])
                for key in ["x", "y", "sizes", "relevant"]}
    combined["group"] = np.concatenate([
        datasets[0]["group"], datasets[1]["group"] + len(datasets[0]["sizes"])
    ])
    final_ranker = train_ranker(combined, iterations, seed, threads)
    final_dir = output / "final"
    final_dir.mkdir(exist_ok=True)
    final_ranker.save_model(str(final_dir / "ranker.cbm"))
    importance = dict(zip(FEATURES, final_ranker.get_feature_importance(type="PredictionValuesChange").tolist()))
    del datasets, combined, ranker, final_ranker
    gc.collect()
    fit_index(data_dir / "catalog.parquet", source, final_dir, cutoff, days, max_user_items)
    (final_dir / "ranking.json").write_text(json.dumps({"mode": mode}), encoding="utf-8")
    report = {
        "cutoff_us": cutoff, "train_cutoff_us": folds[0][1], "valid_cutoff_us": folds[1][1],
        "target_horizon_hours": 24, "query_lookback_hours": 6,
        "seed": seed, "iterations": iterations, "threads": threads,
        "lookback_days": days, "max_user_items": max_user_items,
        "validation_baseline": baseline, "validation_ranker": ranked,
        "selected_mode": mode, "feature_importance": importance,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "caveats": [
            "Current catalog is used in historical folds: historical active-item snapshots are unavailable.",
            "Validation chooses baseline versus ranker; it is not an untouched final test.",
            "Final ranker is refit on both past windows after reporting validation quality.",
            "Zero-target queries contribute zero to the all-query metrics; positive-query metrics are separate.",
        ],
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOG.info("Training completed in %.1f seconds", report["elapsed_seconds"])
    return report


def predict(model_dir: Path, requests_path: Path, output: Path, batch_size: int = 1000,
            threads: int = 8) -> dict:
    started = time.perf_counter()
    model = Recommender(model_dir)
    requests = pl.read_parquet(requests_path)
    if requests["request_id"].n_unique() != requests.height:
        raise ValueError("request_id must be unique")
    mode = json.loads((model_dir / "ranking.json").read_text(encoding="utf-8"))["mode"]
    ranker = None
    if mode == "ranker":
        ranker = CatBoostRanker()
        ranker.load_model(str(model_dir / "ranker.cbm"))
    output.parent.mkdir(parents=True, exist_ok=True)
    unknown, short = 0, 0
    # CSV записывается постепенно; не держим все признаки теста в памяти.
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["request_id", "item_ids"])
        done = 0
        for batch in requests.iter_slices(batch_size):
            candidates, features = [], []
            for row in batch.iter_rows(named=True):
                ids, x = model.candidates(row["user_id"], row["anchor_item_id"], row["anchor_view_offset_us"])
                candidates.append(ids)
                features.append(x)
                unknown += model.item_index(row["anchor_item_id"]) is None
            x = np.concatenate(features)
            scores = (ranker.predict(x, thread_count=threads) if ranker is not None and len(x)
                      else model.baseline_scores(x))
            offset = 0
            for request_id, ids in zip(batch["request_id"], candidates):
                # Тот же tie-break, что в evaluate: исходный порядок кандидатов.
                order = np.argsort(-scores[offset:offset + len(ids)], kind="stable")[:10]
                answer = model.item_id[ids[order]]
                short += len(answer) < 10
                writer.writerow([request_id, " ".join(map(str, answer))])
                offset += len(ids)
            done += batch.height
            LOG.info("Predicted %d/%d", done, requests.height)
    temporary.replace(output)
    report = {"rows": requests.height, "unknown_anchors": int(unknown),
              "rows_shorter_than_10": int(short), "bytes": output.stat().st_size,
              "elapsed_seconds": round(time.perf_counter() - started, 1)}
    output.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOG.info("Prediction complete: %s", report)
    return report
