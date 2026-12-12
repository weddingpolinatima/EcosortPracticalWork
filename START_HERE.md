# Быстрый запуск ЭкоСорт

## Локальный запуск

Требования: Python 3.11 или 3.12, CPU и доступ к интернету для первой загрузки зависимостей, модели и данных. Команды выполняются из папки проекта.

```bash
python -m pip install -r requirements.txt
python run_demo.py --dataset both
```

Обработка отдельного изображения:

```bash
python run_demo.py --image "path/to/photo.jpg"
```

## Google Colab

1. В [Google Colab](https://colab.research.google.com/) открыть **«Файл → Загрузить блокнот»**.
2. Выбрать `EcoSort_Colab.ipynb`.
3. Выполнить **«Среда выполнения → Выполнить всё»**.

Для отдельного изображения в соответствующем разделе ноутбука задаётся `UPLOAD_OWN_IMAGE = True`.

## Результаты

Таблицы и графики сохраняются в `results`. Файл `EcoSort_results.html` содержит обзор результатов. Полное описание модели, данных, параметров запуска и ограничений приведено в [README.md](README.md).
