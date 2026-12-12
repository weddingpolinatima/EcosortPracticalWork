"""Прозрачная оценка результатов на размеченной демонстрационной выборке."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .model import CLASS_NAMES, DEFAULT_REVIEW_THRESHOLD, LABELS_RU, SIX_CLASSES


def evaluate(
    predictions: pd.DataFrame,
    target_labels: Sequence[str] = SIX_CLASSES,
    threshold: float = DEFAULT_REVIEW_THRESHOLD,
) -> dict:
    """Рассчитать метрики без удаления неудобных предсказаний.

    Все шесть возможных ответов модели сохраняются в расчётах. Если при
    проверке выбрано меньше эталонных классов, ответы вне этой подвыборки
    остаются ошибками и отдельными столбцами матрицы ошибок.

    Macro-метрики усредняются по ``target_labels``. Для отсутствующего класса
    используются нули; число примеров каждого класса также возвращается.
    Пороговая оценка носит исследовательский характер: порог не калибровался.
    """
    required = {"true_label", "predicted_label", "score"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Не хватает колонок: {', '.join(sorted(missing))}")
    if predictions.empty:
        raise ValueError("Нельзя оценить пустую выборку.")
    if not 0 <= threshold <= 1:
        raise ValueError("Порог проверки должен находиться между 0 и 1.")
    target_labels = tuple(target_labels)
    if len(set(target_labels)) != len(target_labels) or not target_labels:
        raise ValueError("Список эталонных классов должен быть непустым и уникальным.")
    if not set(target_labels).issubset(CLASS_NAMES):
        raise ValueError("В эталонных классах присутствуют неизвестные модели метки.")

    data = predictions.copy().reset_index(drop=True)
    if data[list(required)].isna().any().any():
        raise ValueError("В колонках разметки, предсказаний или оценок есть пропуски.")
    if not set(data["true_label"]).issubset(target_labels):
        raise ValueError("В выборке есть эталонные метки вне target_labels.")
    if not set(data["predicted_label"]).issubset(CLASS_NAMES):
        raise ValueError("В предсказаниях есть неизвестные модели метки.")
    data["score"] = pd.to_numeric(data["score"], errors="raise")
    if (
        not np.isfinite(data["score"]).all()
        or not data["score"].between(0, 1, inclusive="both").all()
    ):
        raise ValueError("Оценка класса должна быть конечным числом между 0 и 1.")

    true = data["true_label"].to_numpy()
    predicted = data["predicted_label"].to_numpy()
    correct = true == predicted
    accepted = data["score"].to_numpy() >= threshold
    precision, recall, f1, support = precision_recall_fscore_support(
        true, predicted, labels=list(target_labels), zero_division=0
    )
    full_matrix = confusion_matrix(true, predicted, labels=list(CLASS_NAMES))
    row_indices = [CLASS_NAMES.index(label) for label in target_labels]
    matrix = full_matrix[row_indices, :]

    error_columns = [
        column
        for column in ("image_path", "filename", "file_name", "source_url")
        if column in data.columns
    ] + ["true_label", "predicted_label", "score"]
    errors = []
    for record in data.loc[~correct, error_columns].to_dict(orient="records"):
        errors.append(
            {
                key: (float(value) if key == "score" else str(value))
                for key, value in record.items()
            }
        )

    return {
        "n_images": int(len(data)),
        "n_correct": int(correct.sum()),
        "n_errors": int((~correct).sum()),
        "accuracy": float(correct.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "threshold": float(threshold),
        "threshold_note": (
            "Учебный порог; не калибровался и не гарантирует правильность ответа."
        ),
        "coverage": float(accepted.mean()),
        "n_accepted": int(accepted.sum()),
        "n_review": int((~accepted).sum()),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
        "class_counts": {
            label: int((true == label).sum()) for label in target_labels
        },
        "predicted_class_counts": {
            label: int((predicted == label).sum()) for label in CLASS_NAMES
        },
        "true_labels": list(target_labels),
        "predicted_labels": list(CLASS_NAMES),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_all": full_matrix.tolist(),
        "per_class": [
            {
                "label": label,
                "label_ru": LABELS_RU[label],
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(target_labels)
        ],
        "errors": errors,
    }
