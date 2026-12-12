"""Применение готовой модели Trash-Net/SigLIP к фотографиям отходов.

Версия весов и настройки предобработки закреплены контрольными суммами.
Источник модели: https://huggingface.co/prithivMLmods/Trash-Net.
TrashNet входит в обучающие данные модели; демонстрационная подвыборка
этого набора не является независимым тестом обобщающей способности.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import (
    AutoImageProcessor,
    SiglipForImageClassification,
    SiglipImageProcessor,
)

MODEL_ID = "prithivMLmods/Trash-Net"
MODEL_REVISION = "6ee65c533db3702e5cbf196634bf04ed13ef583e"
MODEL_FILENAME = "model.safetensors"
MODEL_SHA256 = "a67e2f6a82914be03cfb85218bc4e7683c8e81fe3fc4a5f9bed3abc8e93757c8"
MODEL_FILES = {
    "config.json": "341bb75a50a7dbd13034e189a02ad7cf54e8a6af28357d66c138a397e0d28c6e",
    "preprocessor_config.json": (
        "9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc"
    ),
    MODEL_FILENAME: MODEL_SHA256,
}
MODEL_URL = (
    f"https://huggingface.co/{MODEL_ID}/resolve/"
    f"{MODEL_REVISION}/{MODEL_FILENAME}"
)

# Порядок классов совпадает с id2label в проверенном config.json.
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
SIX_CLASSES = CLASS_NAMES
LABELS_RU = {
    "cardboard": "Картон",
    "glass": "Стекло",
    "metal": "Металл",
    "paper": "Бумага",
    "plastic": "Пластик",
    "trash": "Прочие отходы",
}
IMAGE_SIZE = (224, 224)
DEFAULT_REVIEW_THRESHOLD = 0.6


def sha256_file(path: str | Path) -> str:
    """Вычислить SHA-256 файла по частям, не загружая его целиком в память."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url: str, destination: Path, expected_sha256: str) -> None:
    """Атомарно сохранить файл только после проверки контрольной суммы."""
    last_error: Exception | None = None
    for attempt in range(3):
        temporary_path: Path | None = None
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "EcoSort-educational-project/1.0"}
            )
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=".ecosort-model-",
                suffix=".download",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                with urllib.request.urlopen(request, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            if sha256_file(temporary_path) != expected_sha256:
                raise ValueError("Контрольная сумма загруженного файла не совпала.")
            os.replace(temporary_path, destination)
            return
        except (OSError, urllib.error.URLError, ValueError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(attempt + 1)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    raise RuntimeError(
        "Не удалось загрузить проверенный файл модели после трёх попыток. "
        "Проверьте доступ к Hugging Face и повторите запуск. "
        f"Источник: {url}"
    ) from last_error


def ensure_model(cache_dir: str | Path = "models") -> Path:
    """Получить каталог с проверенными весами, config и настройками обработки.

    Веса занимают около 372 MB и скачиваются только при первом запуске.
    Контрольные суммы всех трёх файлов проверяются и для существующего кэша.
    Повреждённые или отсутствующие файлы загружаются заново.
    """
    model_dir = Path(cache_dir) / f"trash-net-{MODEL_REVISION[:12]}"
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected_sha256 in MODEL_FILES.items():
        destination = model_dir / filename
        if destination.is_file() and sha256_file(destination) == expected_sha256:
            continue
        print(f"Загружается файл модели: {filename}", flush=True)
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{filename}"
        _download_verified(url, destination, expected_sha256)
    return model_dir


def _read_rgb(image: str | Path | Image.Image) -> Image.Image:
    """Прочитать RGB-изображение с учётом ориентации EXIF."""
    try:
        if isinstance(image, Image.Image):
            return ImageOps.exif_transpose(image).convert("RGB")
        with Image.open(Path(image)) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise ValueError(
            "Не удалось прочитать изображение. Проверьте путь и формат JPG/PNG."
        ) from error


def preprocess_image(
    image: str | Path | Image.Image,
    processor: SiglipImageProcessor | None = None,
) -> np.ndarray:
    """Вернуть float32 NCHW по настройкам SigLIP: RGB, 224×224, [-1, 1].

    В классификаторе всегда используется processor из проверенного локального
    preprocessor_config.json: bilinear resize, /255, mean=std=0.5.
    Изолированный вызов функции использует те же параметры через официальный
    SiglipImageProcessor, без ручной повторной реализации нормализации.
    """
    if processor is None:
        processor = SiglipImageProcessor(
            do_resize=True,
            size={"height": 224, "width": 224},
            resample=Image.Resampling.BILINEAR,
            do_rescale=True,
            rescale_factor=1 / 255,
            do_normalize=True,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        )
    pixels = processor(images=_read_rgb(image), return_tensors="np")["pixel_values"]
    return np.ascontiguousarray(pixels, dtype=np.float32)


class WasteClassifier:
    """Готовый классификатор шести категорий отходов на CPU.

    threshold задаёт учебную пометку «нужна проверка». Это не калибровка
    вероятностей и не гарантия правильности ответа при высокой оценке.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        cache_dir: str | Path = "models",
        threshold: float = DEFAULT_REVIEW_THRESHOLD,
    ) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("Порог проверки должен находиться между 0 и 1.")
        self.threshold = float(threshold)
        self.model_path = (
            ensure_model(cache_dir) if model_path is None else Path(model_path)
        )
        if self.model_path.is_file():
            self.model_path = self.model_path.parent
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Каталог модели не найден: {self.model_path}")
        for filename, expected_sha256 in MODEL_FILES.items():
            path = self.model_path / filename
            if not path.is_file() or sha256_file(path) != expected_sha256:
                raise ValueError(
                    f"Файл {filename} отсутствует или не соответствует версии модели."
                )

        torch.set_num_threads(min(2, os.cpu_count() or 1))
        self.processor = AutoImageProcessor.from_pretrained(
            self.model_path,
            use_fast=False,
            local_files_only=True,
            trust_remote_code=False,
        )
        # Загружаем встроенный класс Transformers и только safetensors.
        # Выполнение кода из репозитория модели не требуется.
        self.model = SiglipForImageClassification.from_pretrained(
            self.model_path, local_files_only=True, use_safetensors=True
        ).to("cpu")
        self.model.eval()
        actual_labels = tuple(
            self.model.config.id2label[index] for index in range(len(CLASS_NAMES))
        )
        if actual_labels != CLASS_NAMES:
            raise ValueError(f"Неожиданный порядок классов модели: {actual_labels}")

    def _predict_batch(self, images: list) -> list[dict]:
        """Получить ответы для одного пакета, применив softmax ровно один раз."""
        rgb_images = [_read_rgb(image) for image in images]
        inputs = self.processor(images=rgb_images, return_tensors="pt")
        started = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            scores = logits.softmax(dim=-1).cpu().numpy()
        latency_ms = (time.perf_counter() - started) * 1000 / len(images)
        if scores.shape != (len(images), len(CLASS_NAMES)):
            raise ValueError(f"Неожиданная форма выхода модели: {scores.shape}")
        if not np.isfinite(scores).all() or not np.allclose(
            scores.sum(axis=1), 1.0, atol=1e-5
        ):
            raise ValueError("Модель вернула некорректные оценки классов.")

        results = []
        for image_scores in scores:
            order = np.argsort(-image_scores, kind="stable")
            label = CLASS_NAMES[int(order[0])]
            best_score = float(image_scores[int(order[0])])
            results.append({
                "predicted_label": label,
                "label_ru": LABELS_RU[label],
                "score": best_score,
                "top3": [
                    {
                        "label": CLASS_NAMES[int(index)],
                        "label_ru": LABELS_RU[CLASS_NAMES[int(index)]],
                        "score": float(image_scores[index]),
                    }
                    for index in order[:3]
                ],
                "probabilities": {
                    name: float(image_scores[index])
                    for index, name in enumerate(CLASS_NAMES)
                },
                "needs_review": best_score < self.threshold,
                "latency_ms": float(latency_ms),
                "inference_batch_size": len(images),
            })
        return results

    def predict(self, image: str | Path | Image.Image) -> dict:
        """Распознать одно фото; latency_ms — время модели и softmax, без I/O."""
        return self._predict_batch([image])[0]

    def batch_predict(
        self, paths: Iterable[str | Path], batch_size: int = 4
    ) -> list[dict]:
        """Обработать фотографии пакетами, сохранив исходный порядок.

        latency_ms — среднее время инференса на фото внутри пакета, включая
        softmax, без чтения и предобработки. Это не время одиночного запроса
        и не полное время выполнения проекта. inference_batch_size показывает
        фактический размер пакета, в том числе последнего неполного пакета.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Размер пакета должен быть положительным целым числом.")
        paths = list(paths)
        results = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            batch_results = self._predict_batch(batch_paths)
            for path, result in zip(batch_paths, batch_results):
                result["image_path"] = str(path)
                results.append(result)
        return results
