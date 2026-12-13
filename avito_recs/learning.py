"""Обучение на временных срезах, проверка и переобучение для выдачи."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .neural import (
    BATCH,
    SETTINGS,
    RankingNet,
    ensemble_scores,
    load_ensemble,
    loss,
    read_day,
)
from .windows import metrics


def train_network(folder, start_day, days, device, settings, prefix=""):
    name, attention, seed, epochs = settings
    torch.manual_seed(seed)
    stats = None
    chunks = []
    for day in range(start_day, days + 1):
        arrays, stats = read_day(folder, day, device, stats)
        # На видеокарте с 16 ГБ храним семь срезов. Остальные переносим
        # из оперативной памяти по одному в начале соответствующей эпохи.
        if device == "cuda" and day >= 8:
            arrays = (arrays[0].cpu(), *arrays[1:])
        chunks.append(arrays)
        del arrays
    model = RankingNet(attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.02, foreach=True)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(epochs):
        lr = .00009 + .000855 * (1 + np.cos(epoch * np.pi / 18))
        optimizer.param_groups[0]["lr"] = lr
        rng = np.random.default_rng(seed + epoch)
        losses = []
        for k in rng.permutation(len(chunks)):
            x, mask, y = chunks[k]
            x = x.to(device)
            for idx in torch.randperm(len(x), device=device).split(BATCH):
                model.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(x[idx] if use_amp else x[idx].float(), mask[idx])
                error = loss(logits, mask[idx], y[idx])
                error.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(error.detach())
            del x
        print(f"{name} {epoch+1}/{epochs} loss={torch.stack(losses).mean().item():.4f}", flush=True)
    torch.save({"attention": attention, "weights": model.state_dict(), "stats": stats},
               folder / f"{prefix}{name}.pt")


def evaluate(folder, day, device, prefix="check_"):
    ensemble = load_ensemble(folder, device, prefix)
    with np.load(folder / f"day{day}.npz") as f:
        sizes, labels = f["sizes"], f["y"]
        args = sizes, f["relevant"], int(f["total"])
        pred = ensemble_scores(ensemble, f["x"], sizes)
    scored, ndcg = metrics(labels, pred, *args)
    # Отдельно измеряем первые 100 до сортировки, полноту всех кандидатов
    # и математический предел NDCG на них. Метки не поступают на вход сети.
    original, _ = metrics(labels, -np.arange(len(labels)), *args)
    oracle, _ = metrics(labels, labels, *args)
    group = np.repeat(np.arange(len(sizes)), sizes)
    hits = np.bincount(group, weights=labels, minlength=len(sizes))
    np.save(folder / f"ndcg_day{day}.npy", ndcg)
    return {**scored, "retrieval_recall100": original["recall100"],
            "recall512": np.mean(hits / args[1]), "oracle_ndcg10": oracle["ndcg10"]}


def learn(folder: Path, days, device):
    device = "cuda" if device == "GPU" else "cpu"
    for setting in SETTINGS:
        train_network(folder, 3, days, device, setting, "check_")
    report = {"days": days, "selection": evaluate(folder, 2, device),
              "holdout": evaluate(folder, 1, device)}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2))
    for setting in SETTINGS:
        train_network(folder, 1, days, device, setting)
    (folder / "ranking.json").write_text(json.dumps({"selected": "neural", "transfer": True}))
    return report
