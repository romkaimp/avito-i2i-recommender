"""Подбор ранжирования по предпоследним суткам и независимая проверка на последних."""

import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .retrieval import FEATURES
from .windows import metrics

BLENDS = {"blend": .5, "rank_heavy": .75, "classifier_heavy": .25}
VARIANTS = ("logloss", "pairwise", *BLENDS)


def fold(output, day):
    with np.load(output / f"day{day}.npz") as f:
        return dict(f)


def train_pool(output, days):
    """Каждая строка принадлежит одному запросу. Сохраняем все его negatives."""
    features, labels, groups = [], [], []
    count = 0
    for day in days:
        d = fold(output, day)
        sizes, y = d["sizes"], d["y"]
        group = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        hits = np.bincount(group, weights=y, minlength=len(sizes))
        useful = (hits > 0) & (hits < sizes)
        keep = useful[group]
        features.append(d["x"][keep])
        labels.append(y[keep])
        groups.append(group[keep] + count)
        count += len(sizes)
    x, y, q = map(np.concatenate, (features, labels, groups))
    del features, labels, groups
    print(f"Training on {len(np.unique(q))} groups / {len(y)} rows", flush=True)
    return Pool(x, y, group_id=q, feature_names=FEATURES)


def fit(pool, name, trees, device, seed):
    cls = CatBoostClassifier if name == "logloss" else CatBoostRanker
    loss = "Logloss" if name == "logloss" else "YetiRank"
    model = cls(loss_function=loss, iterations=trees, depth=7, learning_rate=.07,
                random_seed=seed, l2_leaf_reg=3., border_count=128, task_type=device,
                allow_writing_files=False, thread_count=8, verbose=100)
    model.fit(pool)
    return model


def scores(models, x, sizes, trees=0):
    raw = {}
    for name, model in models.items():
        extra = {"prediction_type": "RawFormulaVal"} if name == "logloss" else {}
        raw[name] = model.predict(x, thread_count=6, ntree_end=trees, **extra)
    if len(raw) == 2:
        # У разных функций потерь разные шкалы. Усредняем после нормализации
        # внутри запроса, чтобы результат не зависел от соседних запросов в батче.
        group = np.repeat(np.arange(len(sizes)), sizes)
        scaled = {}
        for name in ("logloss", "pairwise"):
            z = raw[name]
            centered = z - (np.bincount(group, weights=z, minlength=len(sizes)) / sizes.clip(min=1))[group]
            var = np.bincount(group, weights=centered**2, minlength=len(sizes)) / sizes.clip(min=1)
            scaled[name] = centered / np.sqrt(var[group] + 1e-6)
        for name, weight in BLENDS.items():
            raw[name] = weight * scaled["pairwise"] + (1 - weight) * scaled["logloss"]
    return raw


def evaluate_models(output, day, models, trees):
    d = fold(output, day)
    results = {}
    for name, pred in scores(models, d["x"], d["sizes"], trees).items():
        result, query_scores = metrics(d["y"], pred, d["sizes"], d["relevant"], int(d["total"]))
        print(f"Day {day}, {trees} trees, {name}: {result['ndcg10']:.6f}", flush=True)
        results[name] = result
        if day == 1:
            np.save(output / f"{name}_ndcg_day{day}.npy", query_scores)
    return results


def select(output, models, days, device, trees):
    """Фиксируем параметры на предпоследнем дне до расчёта итоговых метрик."""
    steps = sorted({trees, *range(400, trees, 400)})
    selection = {n: evaluate_models(output, 2, models, n) for n in steps}
    best, selected = max(((n, name) for n in steps for name in VARIANTS),
                         key=lambda p: selection[p[0]][p[1]]["ndcg10"])
    print(f"Selected: {selected}, {best} trees", flush=True)
    holdout = evaluate_models(output, 1, models, best)[selected]
    report = dict(days=days, device=device, trees=best, selected=selected,
                  selection=selection, holdout=holdout)
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def learn(output: Path, days=14, device="GPU", trees=2000):
    # День 2 выбирает модель. День 1 не участвует в выборе или обучении до оценки.
    train = train_pool(output, range(days, 2, -1))
    models = {}
    for name in ("logloss", "pairwise"):
        models[name] = fit(train, name, trees, device, 42)
        models[name].save_model(str(output / f"check_{name}.cbm"))
    del train
    report = select(output, models, days, device, trees)
    selected, best = report["selected"], report["trees"]
    # Только теперь добавляем оба последних окна и переобучаем выбранный вариант.
    train = train_pool(output, range(days, 0, -1))
    for name in models:
        if selected in BLENDS or selected == name:
            model = fit(train, name, best, device, 42)
            model.save_model(str(output / f"{name}.cbm"))
    (output / "ranking.json").write_text(json.dumps({"selected": selected}))
    return report


def load_models(output: Path):
    selected = json.loads((output / "ranking.json").read_text())["selected"]
    models = {}
    for name, cls in [("logloss", CatBoostClassifier), ("pairwise", CatBoostRanker)]:
        if selected in BLENDS or selected == name:
            models[name] = cls().load_model(str(output / f"{name}.cbm"))
    return selected, models
