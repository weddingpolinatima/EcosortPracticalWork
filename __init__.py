"""EcoSort: применение готовой модели для анализа фотографий отходов."""

from .model import (
    CLASS_NAMES,
    LABELS_RU,
    MODEL_ID,
    MODEL_REVISION,
    SIX_CLASSES,
    WasteClassifier,
    ensure_model,
    preprocess_image,
)

__all__ = [
    "CLASS_NAMES",
    "LABELS_RU",
    "MODEL_ID",
    "MODEL_REVISION",
    "SIX_CLASSES",
    "WasteClassifier",
    "ensure_model",
    "preprocess_image",
]
