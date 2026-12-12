# Источники и лицензии

В ЭкоСорт используются опубликованные веса Trash-Net, наборы изображений TrashNet и RealWaste, а также открытые библиотеки Python. Ниже приведены источники, закреплённые версии и условия использования.

Веса загружаются из репозитория модели. Для фотографий, включая примеры в отчётах, действуют лицензии соответствующих наборов данных.

## 1. Модель prithivMLmods/Trash-Net

- Публикатор готовых весов: **prithivMLmods**.
- Репозиторий: [prithivMLmods/Trash-Net](https://huggingface.co/prithivMLmods/Trash-Net).
- Архитектура: `SiglipForImageClassification`; базовая модель — [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224).
- Версия: `6ee65c533db3702e5cbf196634bf04ed13ef583e`.
- Файл: `model.safetensors`, 371 580 296 байт.
- SHA256: `a67e2f6a82914be03cfb85218bc4e7683c8e81fe3fc4a5f9bed3abc8e93757c8`.
- Заявленная в карточке лицензия: **Apache-2.0**.
- Текст лицензии: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

Веса и конфигурации загружаются из закреплённой версии репозитория. Согласно карточке модели, классификатор дообучен на TrashNet; эта связь учитывается при интерпретации результатов.

## 2. TrashNet

- Авторы набора и исходной работы: **Gary Thung и Mindy Yang**.
- Официальный репозиторий: [garythung/trashnet](https://github.com/garythung/trashnet).
- Версия: `6fa2b878c6c1b4304b91109070ce0edf9279bb31`.
- Архив: `data/dataset-resized.zip`.
- SHA256 архива: `0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2`.
- Уведомление из лицензии: **Copyright (c) 2017 Gary Thung**.
- Лицензия репозитория: **MIT**.
- Первоисточник полного текста: [LICENSE в закреплённой версии](https://github.com/garythung/trashnet/blob/6fa2b878c6c1b4304b91109070ce0edf9279bb31/LICENSE).

При распространении материалов TrashNet сохраняются уведомление об авторском праве и полный текст MIT. Копия лицензии включена в `licenses/TrashNet_LICENSE.txt`.

## 3. RealWaste

- Авторы: **Sam Single, Saeid Iranmanesh, Raad Raad**.
- Официальный репозиторий автора: [sam-single/realwaste](https://github.com/sam-single/realwaste).
- Версия: `156e8e9154eeb163df30fcfd767f55b19633bb06`.
- Публикация: Single, S.; Iranmanesh, S.; Raad, R. **RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning**. *Information* 2023, 14(12), 633. [DOI: 10.3390/info14120633](https://doi.org/10.3390/info14120633).
- DOI набора в UCI: [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G).

Для изображений из выбранного GitHub-источника указана лицензия **CC BY-NC-SA 4.0**: атрибуция авторам, некоммерческое использование и распространение производных материалов на тех же условиях. [Текст лицензии](https://creativecommons.org/licenses/by-nc-sa/4.0/). Уведомление включено в `licenses/RealWaste_NOTICE.txt`.

**Расхождение метаданных:** [карточка UCI](https://archive.ics.uci.edu/dataset/908/realwaste) указывает CC BY 4.0, официальный GitHub-репозиторий — CC BY-NC-SA 4.0. Поскольку изображения загружаются из GitHub, в проекте сохранены условия этого источника.

Использование в ЭкоСорт: некоммерческая демонстрация, сопоставление общих классов, изменение размера при обработке и показ примеров с атрибуцией. Исходные метки и происхождение фотографий сохраняются.

## 4. Зависимости Python

Библиотеки перечислены в `requirements.txt` и устанавливаются отдельно. Для каждой зависимости действуют условия её лицензии.

## 5. Ограничения сведений об обучении

TrashNet указан в карточке модели как обучающий набор. Отсутствие пересечения RealWaste с полным обучением не подтверждено. Поднаборы также использовались при выборе модели и проверке реализации, поэтому приведённые результаты характеризуют демонстрационный запуск.

Дата проверки источников и закреплённых версий: 11 декабря 2026 года.
