"""Загрузка воспроизводимых подвыборок TrashNet и RealWaste.

Список файлов зафиксирован в ``data/source_manifest.json`` до инференса.
Функции проверяют контрольные суммы и не используют предсказания модели
для отбора изображений. После первой загрузки проверенный кэш работает
без интернета.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import pandas as pd


DOWNLOAD_TIMEOUT = 45
DOWNLOAD_ATTEMPTS = 3
MAX_DOWNLOAD_WORKERS = 4
CHUNK_SIZE = 1024 * 1024
DATA_COLUMNS = [
    "dataset",
    "true_label",
    "image_path",
    "source_url",
    "sha256",
    "source_label",
]


class DataDownloadError(RuntimeError):
    """Данные не удалось получить или проверить."""


class _ChecksumError(ValueError):
    """Размер или контрольная сумма не совпадают с манифестом."""


def load_source_manifest(project_root: Path) -> dict[str, Any]:
    """Прочитать источники, лицензии и фиксированную выборку без сети."""
    path = Path(project_root).expanduser().resolve() / "data/source_manifest.json"
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        raise DataDownloadError(
            "Не удалось прочитать data/source_manifest.json. "
            "Запускайте проект из распакованного архива целиком или выполните "
            "ячейку подготовки файлов в Colab."
        ) from error


def _verify_file(
    path: Path,
    *,
    size_bytes: int,
    sha256: str | None = None,
    git_blob_sha1: str | None = None,
) -> str:
    """Проверить файл и вернуть SHA-256, в том числе для RealWaste.

    Git хранит SHA-1 не от одних байтов, а от заголовка ``blob SIZE\\0``
    вместе с содержимым. Это позволяет сверить raw-файл с деревом репозитория.
    """
    actual_size = path.stat().st_size
    if actual_size != size_bytes:
        raise _ChecksumError(
            f"Размер {path.name}: {actual_size} байт вместо {size_bytes}."
        )
    sha256_hash = hashlib.sha256()
    blob_hash = hashlib.sha1(f"blob {actual_size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            sha256_hash.update(chunk)
            blob_hash.update(chunk)
    digest = sha256_hash.hexdigest()
    if sha256 is not None and digest != sha256:
        raise _ChecksumError(f"Не совпадает SHA-256 файла {path.name}.")
    if git_blob_sha1 is not None and blob_hash.hexdigest() != git_blob_sha1:
        raise _ChecksumError(f"Не совпадает Git blob SHA-1 файла {path.name}.")
    return digest


def _cached_digest(path: Path, **checks: Any) -> str | None:
    """Повторно проверить кэш; повреждённый файл будет загружен заново."""
    if not path.is_file():
        return None
    try:
        return _verify_file(path, **checks)
    except _ChecksumError:
        return None


def _download_verified(url: str, target: Path, **checks: Any) -> str:
    """Загрузить с повторами и заменить кэш только проверенными байтами."""
    target.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(DOWNLOAD_ATTEMPTS):
        temporary_path: Path | None = None
        try:
            request = Request(url, headers={"User-Agent": "EcoSort-Study/1.0"})
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".part",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                with urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                    total_size = 0
                    for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                        total_size += len(chunk)
                        if total_size > checks["size_bytes"]:
                            raise _ChecksumError(
                                "Загруженный файл больше указанного в манифесте."
                            )
                        output.write(chunk)
            digest = _verify_file(temporary_path, **checks)
            os.replace(temporary_path, target)
            return digest
        except (URLError, OSError, TimeoutError, _ChecksumError) as error:
            last_error = error
            if attempt + 1 < DOWNLOAD_ATTEMPTS:
                time.sleep(attempt + 1)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    raise DataDownloadError(
        f"Не удалось загрузить и проверить {target.name} "
        f"за {DOWNLOAD_ATTEMPTS} попытки. Проверьте подключение к интернету "
        "и доступ к источнику; затем повторите ячейку. "
        f"Источник: {url}. Причина: {last_error}"
    ) from last_error


def _write_verified_bytes(data: bytes, target: Path, **checks: Any) -> str:
    """Безопасно сохранить один перечисленный в манифесте файл из ZIP."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".part",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            output.write(data)
        digest = _verify_file(temporary_path, **checks)
        os.replace(temporary_path, target)
        return digest
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _select_samples(
    manifest: dict[str, Any], dataset: str, per_class: int
) -> list[dict[str, Any]]:
    """Взять первые N файлов каждого класса из фиксированного списка."""
    labels = manifest["selection"]["common_labels"]
    selected = []
    for label in labels:
        candidates = [
            sample
            for sample in manifest[dataset]["samples"]
            if sample["label"] == label
        ]
        if len(candidates) != 10:
            raise DataDownloadError(
                f"В манифесте {dataset}/{label} должно быть 10 файлов. "
                "Восстановите исходный source_manifest.json."
            )
        selected.extend(candidates[:per_class])
    return selected


def _target_path(cache_root: Path, sample: dict[str, Any]) -> Path:
    """Создать путь кэша из метки и имени; не доверять ZIP-путям."""
    source_path = PurePosixPath(
        sample.get("archive_member", sample.get("path", ""))
    )
    label = sample["label"]
    if (
        source_path.is_absolute()
        or ".." in source_path.parts
        or not source_path.name
        or PurePosixPath(label).name != label
        or label in {".", ".."}
    ):
        raise DataDownloadError("В манифесте обнаружен некорректный путь файла.")
    return cache_root / label / source_path.name


def _record(
    sample: dict[str, Any], path: Path, source_url: str, digest: str
) -> dict[str, str]:
    return {
        "dataset": sample["dataset"],
        "true_label": sample["label"],
        "image_path": str(path),
        "source_url": source_url,
        "sha256": digest,
        "source_label": sample.get("source_label", sample["label"]),
    }


def _prepare_trashnet(
    root: Path, source: dict[str, Any], samples: list[dict[str, Any]]
) -> list[dict[str, str]]:
    cache_root = root / "data/cache/trashnet"
    paths = [_target_path(cache_root, sample) for sample in samples]
    digests = [
        _cached_digest(
            path, size_bytes=sample["size_bytes"], sha256=sample["sha256"]
        )
        for sample, path in zip(samples, paths)
    ]
    # Полностью подготовленная подвыборка не требует повторной загрузки ZIP.
    if any(digest is None for digest in digests):
        archive_path = (
            root / "data/cache/archives" / f"trashnet-{source['commit']}.zip"
        )
        archive_checks = {
            "size_bytes": source["zip_size_bytes"],
            "sha256": source["zip_sha256"],
        }
        if _cached_digest(archive_path, **archive_checks) is None:
            _download_verified(source["zip_url"], archive_path, **archive_checks)
        try:
            with ZipFile(archive_path) as archive:
                for index, (sample, path) in enumerate(zip(samples, paths)):
                    if digests[index] is not None:
                        continue
                    # extractall не используется: читаем только заданные JPEG.
                    member = sample["archive_member"]
                    info = archive.getinfo(member)
                    if info.file_size != sample["size_bytes"]:
                        raise _ChecksumError(
                            f"Размер {member} внутри архива не совпадает."
                        )
                    digests[index] = _write_verified_bytes(
                        archive.read(member),
                        path,
                        size_bytes=sample["size_bytes"],
                        sha256=sample["sha256"],
                    )
        except (BadZipFile, KeyError, OSError, _ChecksumError) as error:
            raise DataDownloadError(
                "Не удалось извлечь проверенную подвыборку TrashNet: "
                f"{error}"
            ) from error
    return [
        _record(sample, path, source["zip_url"], digest)
        for sample, path, digest in zip(samples, paths, digests)
    ]


def _prepare_realwaste(
    root: Path, samples: list[dict[str, Any]]
) -> list[dict[str, str]]:
    cache_root = root / "data/cache/realwaste"

    def prepare_one(sample: dict[str, Any]) -> dict[str, str]:
        path = _target_path(cache_root, sample)
        checks = {
            "size_bytes": sample["size_bytes"],
            "git_blob_sha1": sample["git_blob_sha1"],
        }
        digest = _cached_digest(path, **checks)
        if digest is None:
            digest = _download_verified(sample["url"], path, **checks)
        return _record(sample, path, sample["url"], digest)

    # executor.map сохраняет порядок манифеста независимо от скорости сети.
    with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS) as executor:
        return list(executor.map(prepare_one, samples))


def prepare_dataset(
    project_root: Path, dataset: str = "trashnet", per_class: int = 10
) -> pd.DataFrame:
    """Получить проверенную подвыборку из 6 классов, по 1–10 фото на класс.

    Parameters
    ----------
    project_root:
        Каталог проекта, содержащий ``data/source_manifest.json``.
    dataset:
        ``"trashnet"`` либо ``"realwaste"``.
    per_class:
        Число файлов каждого класса. 10 даёт 60 изображений на источник.
        Меньшие значения берут начало той же заранее зафиксированной выборки.

    Returns
    -------
    pandas.DataFrame
        dataset, true_label, image_path, source_url, sha256, source_label.
        image_path — абсолютный путь к локальному проверенному изображению.

    Notes
    -----
    Подвыборка определена с seed=42 до запуска модели. Пересечение исходных
    данных с обучением сторонней модели неизвестно; это воспроизводимая
    проверка прототипа, а не доказательство качества на независимом тесте.
    """
    if dataset not in {"trashnet", "realwaste"}:
        raise ValueError("dataset должен быть 'trashnet' или 'realwaste'.")
    if isinstance(per_class, bool) or not isinstance(per_class, int):
        raise ValueError("per_class должен быть целым числом от 1 до 10.")
    if not 1 <= per_class <= 10:
        raise ValueError("per_class должен быть целым числом от 1 до 10.")
    root = Path(project_root).expanduser().resolve()
    manifest = load_source_manifest(root)
    samples = _select_samples(manifest, dataset, per_class)
    if dataset == "trashnet":
        records = _prepare_trashnet(root, manifest[dataset], samples)
    else:
        records = _prepare_realwaste(root, samples)
    frame = pd.DataFrame.from_records(records, columns=DATA_COLUMNS)
    frame.attrs["selection_seed"] = manifest["selection"]["seed"]
    frame.attrs["per_class"] = per_class
    frame.attrs["source_manifest"] = "data/source_manifest.json"
    return frame
