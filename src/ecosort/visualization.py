"""Наглядные графики для ноутбука и отчёта EcoSort."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .model import LABELS_RU, SIX_CLASSES


def _finish(figure: plt.Figure, output_path: str | Path | None) -> plt.Figure:
    """Сохранить график при необходимости и вернуть Figure для Jupyter."""
    # Дополнительный вертикальный интервал отделяет многострочные подписи
    # следующего ряда от фотографий предыдущего ряда.
    figure.tight_layout(pad=1.5, h_pad=4.5, w_pad=1.5)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    return figure


def plot_confusion_matrix(
    report: dict, output_path: str | Path | None = None
) -> plt.Figure:
    """Показать все возможные ответы модели, включая ошибочные."""
    matrix = np.asarray(report["confusion_matrix"], dtype=int)
    true_labels = report["true_labels"]
    predicted_labels = report["predicted_labels"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        figure, axis = plt.subplots(figsize=(11, 6.4))
        image = axis.imshow(matrix, cmap="Greens", vmin=0)
        axis.set_xticks(range(len(predicted_labels)))
        axis.set_xticklabels(
            [LABELS_RU[label] for label in predicted_labels],
            rotation=35,
            ha="right",
        )
        axis.set_yticks(range(len(true_labels)))
        axis.set_yticklabels([LABELS_RU[label] for label in true_labels])
        axis.set_xlabel("Предсказание модели")
        axis.set_ylabel("Эталонная категория")
        axis.set_title("Матрица ошибок · количество фотографий", pad=15)
        maximum = max(int(matrix.max()), 1)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = int(matrix[row, column])
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > maximum * 0.55 else "#16372A",
                )
        figure.colorbar(image, ax=axis, label="Число фотографий", shrink=0.8)
        return _finish(figure, output_path)


def plot_class_distribution(
    data: pd.DataFrame,
    output_path: str | Path | None = None,
    labels: Sequence[str] = SIX_CLASSES,
) -> plt.Figure:
    """Показать состав размеченной выборки; это число фото, а не масса отходов."""
    counts = data["true_label"].value_counts().reindex(list(labels), fill_value=0)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        figure, axis = plt.subplots(figsize=(10, 4.8))
        bars = axis.bar(
            [LABELS_RU[label] for label in labels], counts.to_numpy(), color="#27845E"
        )
        axis.bar_label(bars, padding=4)
        axis.set_ylabel("Количество фотографий")
        axis.set_title("Состав демонстрационной выборки", pad=15)
        axis.set_ylim(0, max(1, int(counts.max())) * 1.18)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
        axis.set_axisbelow(True)
        return _finish(figure, output_path)


def _diverse_rows(data: pd.DataFrame, count: int) -> pd.DataFrame:
    """По возможности показать разные эталонные категории без случайного отбора."""
    first_per_class = data.drop_duplicates("true_label").head(count)
    remainder = data.loc[~data.index.isin(first_per_class.index)]
    return pd.concat([first_per_class, remainder]).head(count)


def plot_predictions_gallery(
    predictions: pd.DataFrame,
    output_path: str | Path | None = None,
    mode: str = "mixed",
    n: int = 8,
) -> plt.Figure:
    """Показать удачные примеры, ошибки или их смесь.

    Для ``mixed`` по возможности берётся половина правильных и половина
    ошибочных ответов. Галерея иллюстрирует поведение, а качество измеряется
    по всей выборке в ``evaluate``; доля ошибок в галерее не является метрикой.
    """
    required = {"image_path", "true_label", "predicted_label", "score"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Для галереи нужны колонки: {sorted(required)}")
    if mode not in {"mixed", "correct", "errors"}:
        raise ValueError("mode должен быть mixed, correct или errors.")
    if not 1 <= n <= 24:
        raise ValueError("Для галереи выберите от 1 до 24 изображений.")
    data = predictions.copy().reset_index(drop=True)
    correct = data["true_label"] == data["predicted_label"]
    if mode == "correct":
        selected = _diverse_rows(data.loc[correct], n)
    elif mode == "errors":
        selected = _diverse_rows(data.loc[~correct], n)
    else:
        selected = pd.concat(
            [
                _diverse_rows(data.loc[correct], math.ceil(n / 2)),
                _diverse_rows(data.loc[~correct], n // 2),
            ]
        )
        remainder = data.loc[~data.index.isin(selected.index)]
        selected = pd.concat([selected, _diverse_rows(remainder, n)]).head(n)

    if selected.empty:
        with plt.rc_context({"font.family": "DejaVu Sans"}):
            figure, axis = plt.subplots(figsize=(8, 2))
            axis.axis("off")
            axis.text(0.5, 0.5, "Нет примеров для выбранного режима", ha="center")
            return _finish(figure, output_path)

    columns = min(4, len(selected))
    rows = math.ceil(len(selected) / columns)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        figure, axes = plt.subplots(
            rows, columns, figsize=(4.0 * columns, 3.8 * rows), squeeze=False
        )
        for axis in axes.flat:
            axis.axis("off")
        for axis, (_, record) in zip(axes.flat, selected.iterrows()):
            with Image.open(Path(record["image_path"])) as opened:
                rgb_image = ImageOps.exif_transpose(opened).convert("RGB")
            axis.imshow(rgb_image)
            is_correct = record["true_label"] == record["predicted_label"]
            title = (
                f"Эталон: {LABELS_RU[record['true_label']]}\n"
                f"Модель: {LABELS_RU[record['predicted_label']]}\n"
                f"Оценка класса: {record['score']:.1%} · "
                f"{'верно' if is_correct else 'ошибка'}"
            )
            axis.set_title(title, color="#17633F" if is_correct else "#B23A32")
        figure.suptitle("Примеры работы модели", fontsize=15, y=1.02)
        return _finish(figure, output_path)
