# data

В этой директории находятся входные данные, промежуточные артефакты и итоговые файлы для пайплайна обучения и инференса.

## Содержимое

### Исходные файлы
- `train_target.parquet` — таргеты для train.
- `sample_submit.parquet` — пример файла сабмита.
- `train_main_features.parquet` — основной набор train-признаков.
- `train_extra_features.parquet` — дополнительный набор train-признаков.
- `test_main_features.parquet` — основной набор test-признаков.
- `test_extra_features.parquet` — дополнительный набор test-признаков.

### Производные файлы
- `train_wide_features.parquet` — объединение `train_main_features.parquet` и `train_extra_features.parquet`.
- `test_wide_features.parquet` — объединение `test_main_features.parquet` и `test_extra_features.parquet`.
- `train_meta_features.parquet` — мета-признаки для train.
- `test_meta_features.parquet` — мета-признаки для test.

### Результаты работы пайплайна
- `selected_features/` — выбранные признаки по каждому таргету.
- `my_submit.parquet` — итоговый сабмит.

## Замечания
- Часть файлов в этой директории скачивается автоматически.
- Часть файлов создаётся скриптами пайплайна.
- `*_wide_features.parquet` — это широкие таблицы признаков, полученные горизонтальным объединением main и extra.
- `selected_features/` содержит кэш результатов отбора признаков, чтобы не пересчитывать их повторно.

