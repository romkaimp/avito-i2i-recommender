"""Списочное ранжирование с общей моделью для трёх связанных задач."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .retrieval import FEATURES, WIDTH

SEEN = FEATURES.index("seen")
BATCH = 96
DIMENSIONS = len(FEATURES)


class RankingNet(nn.Module):
    """Оцениваем весь запрос вместе. Порядок кандидатов не используется."""

    def __init__(self, attention=True, dimensions=DIMENSIONS):
        super().__init__()
        if attention:
            self.attention = nn.Linear(96, 3 * 64)
            self.out = nn.Linear(64, 96)
            self.norm = nn.LayerNorm(96)
        self.encode = nn.Sequential(
            nn.Linear(dimensions, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(.10),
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
    x = torch.zeros((len(sizes) * WIDTH, raw.shape[1]), device=device, dtype=torch.float16)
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
    model = RankingNet(checkpoint["attention"], len(checkpoint["stats"][0])).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["stats"]


# Параметры выбраны на предпоследних сутках. У обеих моделей одинаковая
# косинусная кривая скорости обучения на 18 эпох с остановкой чуть раньше.
SETTINGS = (("attention", True, 43, 15), ("context", False, 44, 15))


def load_ensemble(folder, device="cpu", prefix=""):
    return [load_network(folder / f"{prefix}{s[0]}.pt", device) for s in SETTINGS]


def ensemble_scores(ensemble, x, sizes):
    return np.mean([predict_scores(model, scale, x, sizes) for model, scale in ensemble], axis=0)
