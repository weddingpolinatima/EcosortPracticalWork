"""Запуск воспроизводимого исследования и распознавание своего изображения.

Примеры:
    python run_demo.py --dataset both
    python run_demo.py --image my_photo.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecosort.data import prepare_dataset
from ecosort.evaluation import evaluate
from ecosort.model import MODEL_ID, MODEL_REVISION, WasteClassifier
from ecosort.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_predictions_gallery,
)


def make_portable(value, project_root: Path):
    """Убрать абсолютные пути рабочей машины из публикуемых результатов."""
    prefix = str(project_root.resolve()) + "/"
    if isinstance(value, dict):
        return {key: make_portable(item, project_root) for key, item in value.items()}
    if isinstance(value, list):
        return [make_portable(item, project_root) for item in value]
    if isinstance(value, str) and value.startswith(prefix):
        return value[len(prefix):]
    return value


def run_experiment(
    project_root: Path,
    classifier: WasteClassifier,
    datasets: tuple[str, ...] = ("trashnet", "realwaste"),
    per_class: int = 10,
    threshold: float = 0.6,
) -> tuple[pd.DataFrame, dict]:
    """Загрузить фиксированные подвыборки, получить ответы и сохранить анализ."""
    output_dir = project_root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    reports = {}
    summary = []

    for dataset in datasets:
        print(f"\nДанные: {dataset}, по {per_class} фотографий каждого класса.", flush=True)
        metadata = prepare_dataset(project_root, dataset, per_class)
        print(f"Классификация {len(metadata)} фотографий...", flush=True)
        answers = pd.DataFrame(classifier.batch_predict(metadata.image_path.tolist()))
        answers = answers.drop(columns=["image_path"], errors="ignore")
        predictions = pd.concat([metadata.reset_index(drop=True), answers], axis=1)
        predictions["correct"] = predictions.true_label == predictions.predicted_label
        report = evaluate(predictions, threshold=threshold)
        name = str(metadata.dataset.iloc[0])
        reports[name] = report
        frames.append(predictions)
        summary.append({
            "dataset": name,
            "images": report["n_images"],
            "correct": report["n_correct"],
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "review_count": report["n_review"],
            "coverage_at_threshold": report["coverage"],
            "accuracy_above_threshold": report["accepted_accuracy"],
        })

        # Все ошибки остаются в CSV и метриках; галерея лишь иллюстрирует их.
        plot_confusion_matrix(report, output_dir / f"{dataset}_confusion.png")
        plt.close("all")
        plot_class_distribution(predictions, output_dir / f"{dataset}_distribution.png")
        plt.close("all")
        plot_predictions_gallery(
            predictions, output_dir / f"{dataset}_examples.png", mode="mixed", n=8
        )
        plt.close("all")
        plot_predictions_gallery(
            predictions, output_dir / f"{dataset}_errors.png", mode="errors", n=6
        )
        plt.close("all")
        pd.DataFrame(report["per_class"]).to_csv(
            output_dir / f"{dataset}_per_class.csv", index=False, encoding="utf-8-sig"
        )
        print(
            f"{name}: {report['n_correct']}/{report['n_images']} правильных; "
            f"accuracy={report['accuracy']:.1%}; macro-F1={report['macro_f1']:.3f}",
            flush=True,
        )

    combined = pd.concat(frames, ignore_index=True)
    portable = combined.copy()
    portable["image_path"] = portable.image_path.map(
        lambda value: make_portable(value, project_root)
    )
    for column in ("top3", "probabilities"):
        if column in portable:
            portable[column] = portable[column].map(
                lambda value: json.dumps(value, ensure_ascii=False)
            )
    portable.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    portable.loc[~portable.correct].to_csv(
        output_dir / "errors.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(summary).to_csv(output_dir / "summary.csv", index=False)
    payload = {
        "created_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "sample_seed": 42,
        "samples_per_class": per_class,
        "note": (
            "Демонстрационные выборки, а не гарантированно независимый тест. "
            "Данные не использовались для обучения или настройки весов в этом проекте. "
            "Порог проверки выбран до эксперимента и не калибровался."
        ),
        "datasets": reports,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(make_portable(payload, project_root), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return combined, payload


def main() -> None:
    parser = argparse.ArgumentParser(description="ЭкоСорт: распознавание отходов по фото")
    parser.add_argument("--dataset", choices=["both", "trashnet", "realwaste"], default="both")
    parser.add_argument("--per-class", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--image", type=Path, help="Своё изображение вместо исследования")
    parser.add_argument("--model-path", type=Path, help="Уже загруженные локальные веса")
    args = parser.parse_args()
    classifier = WasteClassifier(
        model_path=args.model_path,
        cache_dir=PROJECT_ROOT / "models",
        threshold=args.threshold,
    )
    if args.image:
        result = classifier.predict(args.image)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    datasets = ("trashnet", "realwaste") if args.dataset == "both" else (args.dataset,)
    run_experiment(PROJECT_ROOT, classifier, datasets, args.per_class, args.threshold)
    print("\nРезультаты сохранены в папке results.")


if __name__ == "__main__":
    main()
