"""Списочное ранжирование с общей моделью для трёх связанных задач."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .retrieval import FEATURES, WIDTH
from .windows import metrics

SEEN = FEATURES.index("seen")
BATCH = 96


class RankingNet(nn.Module):
    """Оцениваем весь запрос вместе. Порядок кандидатов не используется."""

    def __init__(self, attention=True):
        super().__init__()
        if attention:
            self.attention = nn.Linear(96, 3 * 64)
            self.out = nn.Linear(64, 96)
            self.norm = nn.LayerNorm(96)
        self.encode = nn.Sequential(
            nn.Linear(len(FEATURES), 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(.10),
            nn.Linear(192, 96), nn.LayerNorm(96), nn.SiLU(),
        )
        self.combine = nn.Sequential(nn.Linear(96 * 3, 128), nn.SiLU(), nn.Linear(128, 96))
        self.head = nn.Sequential(nn.Dropout(.12), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, x, mask):
        # После нормализации бинарного признака положительное значение означает 1.
        seen = x[:, :, SEEN] > 0
        e = self.encode(x)
        if hasattr(self, "attention"):
            # Две головы внимания по 32 компоненты. Пустые позиции исключены.
            projected = self.attention(e).view(*x.shape[:2], 3, 2, 32)
            q, k, v = projected.permute(2, 0, 3, 1, 4).unbind(0)
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
            mixed = att.transpose(1, 2).reshape(*x.shape[:2], 64)
            e = self.norm(e + self.out(mixed))

        def average(selected):
            total = (e * selected[..., None]).sum(1)
            return total / selected.sum(1, keepdim=True).clamp(min=1)

        # Отдельно учитываем конкуренцию среди знакомых и новых предложений.
        peak = e.masked_fill(~mask[..., None], -100).amax(1)
        summary = torch.cat([average(mask & seen), average(mask & ~seen), peak], dim=1)
        gate = self.combine(summary).sigmoid()
        return self.head(e * (1 + gate[:, None, :])).float()


def loss(logits, mask, targets):
    """Первый выход предсказывает сообщение, ещё два поясняют путь к нему."""
    def list_loss(score, positive):
        log_prob = score.masked_fill(~mask, -1e5).log_softmax(dim=1)
        return -(positive * log_prob).sum(1) / positive.sum(1).clamp(min=1)

    contact, action = targets.unbind(-1)
    rank = list_loss(logits[:, :, 0], contact)
    activity = list_loss(logits[:, :, 1], action)
    conditional = F.binary_cross_entropy_with_logits(logits[:, :, 2], contact, reduction="none")
    conversion = (conditional * action).sum(1) / action.sum(1).clamp(min=1)
    return (rank + .45 * activity + .6 * conversion).mean()


def fit_scale(raw, device):
    """Один обучающий день задаёт масштаб для всех дней и инференса."""
    sample = torch.as_tensor(raw[::10], device=device)
    scale = sample.abs().mean(0).clamp(min=1e-5, max=1)
    z = sample.sign() * torch.log1p(sample.abs() / scale)
    return scale, z.mean(0), z.std(0, correction=int(len(z) > 1)).clamp(min=.05)


def pack(raw, sizes, stats):
    """Преобразуем плоские признаки в запросы с маской допустимых позиций."""
    scale, mean, std = stats
    device = scale.device
    mask = torch.as_tensor(np.arange(WIDTH) < sizes[:, None], device=device)
    indices = mask.flatten().nonzero().flatten()
    x = torch.zeros((len(sizes) * WIDTH, len(FEATURES)), device=device, dtype=torch.float16)
    for start in range(0, len(raw), 100_000):
        block = slice(start, start + 100_000)
        z = torch.as_tensor(raw[block], device=device)
        z = z.sign() * torch.log1p(z.abs() / scale)
        x[indices[block]] = ((z - mean) / std).clamp(-6, 6).half()
    return x.view(len(sizes), WIDTH, -1), mask


def read_day(folder, day, device, stats):
    with np.load(folder / f"day{day}.npz") as f:
        raw, sizes = f["x"], f["sizes"]
        if stats is None:
            stats = fit_scale(raw, device)
        x, mask = pack(raw, sizes, stats)
        y = torch.zeros((*mask.shape, 2), device=device)
        both = np.column_stack([f["y"], f["seen_next"]])
        y[mask] = torch.as_tensor(both, device=device, dtype=torch.float32)
    return (x, mask, y), stats


@torch.inference_mode()
def predict_scores(model, stats, raw, sizes):
    x, mask = pack(raw, sizes, stats)
    result = []
    for features, valid in zip(x.split(BATCH), mask.split(BATCH)):
        output = model(features.float(), valid)
        result.append(output[:, :, 0][valid])
    return torch.cat(result).cpu().numpy()


def load_network(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = RankingNet(checkpoint["attention"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["stats"]


# Параметры выбраны на предпоследних сутках. У обеих моделей одинаковая
# косинусная кривая скорости обучения на 18 эпох с остановкой чуть раньше.
SETTINGS = (("attention", True, 43, 16), ("context", False, 44, 15))


def train_network(folder, start_day, days, device, settings, prefix=""):
    name, attention, seed, epochs = settings
    torch.manual_seed(seed)
    stats = None
    chunks = []
    for day in range(start_day, days + 1):
        arrays, stats = read_day(folder, day, device, stats)
        chunks.append(arrays)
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
            for idx in torch.randperm(len(x), device=device).split(BATCH):
                model.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(x[idx] if use_amp else x[idx].float(), mask[idx])
                error = loss(logits, mask[idx], y[idx])
                error.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(error.detach())
        print(f"{name} {epoch+1}/{epochs} loss={torch.stack(losses).mean().item():.4f}", flush=True)
    torch.save(dict(attention=attention, weights=model.state_dict(), stats=stats),
               folder / f"{prefix}{name}.pt")


def load_ensemble(folder, device="cpu", prefix=""):
    return [load_network(folder / f"{prefix}{s[0]}.pt", device) for s in SETTINGS]


def ensemble_scores(ensemble, x, sizes):
    return np.mean([predict_scores(model, scale, x, sizes) for model, scale in ensemble], axis=0)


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
    (folder / "ranking.json").write_text(json.dumps({"selected": "neural"}))
    return report
