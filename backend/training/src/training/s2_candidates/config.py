from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EaseSettings:
    """EASE с априором MAL (E15): подобрано на val.

    :cvar regularization: λ обычного EASE на Shikimori (и для столбцов аниме, которых нет в MAL).
    :cvar prior_regularization: λ EASE, обученного только на MAL (априор B0).
    :cvar prior_strength: Сила, с которой столбцы аниме из MAL тянутся к B0.
    :cvar negative_weight: Во сколько раз негатив истории (оценка ниже средней) отталкивает кандидатов.
    :cvar alpha: Усиление положительной метки r в эксперименте E24.
    """

    regularization: float = 100.0
    prior_regularization: float = 3000.0
    prior_strength: float = 1000.0
    negative_weight: float = 0.5
    alpha: float = 1.0


EASE = EaseSettings()

# E28: первые 80 мест сохраняем за EASE, остальные заполняем по содержанию.
CONTENT_SLOTS = 20

SBERT_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SBERT_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SBERT_WEIGHTS = "onnx/model_quint8_avx2.onnx"
SBERT_BATCH_SIZE = 32
