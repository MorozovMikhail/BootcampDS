# Ранжирование объявлений

Решение задачи с ранжированием объявлений в поиске (NDCG@10).

## Как запустить

1. Положить в папку с проектом файлы `train.csv.gz` и `test.csv.gz`

2. Установить библиотеки:

```
pip install -r requirements.txt
```

3. Обучить модель и сделать прогноз для теста:

```
python solve.py --data . --output submission.csv
```

Если добавить `--validate`, то сначала посчитается NDCG@10 на валидации. Всё вместе работает минут 8-10.

4. Упаковать ответ для степика:

```
python pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
```

Если файл `submission-top10.txt` уже есть, его надо сначала удалить, иначе скрипт выдаст ошибку.

## Файлы

- `solve.py` - обучение модели и прогноз
- `ranking/features.py` - признаки
- `ranking/model.py` - модель
- `ranking/metric.py` - метрика NDCG@10
- `pack_submission.py` - упаковка ответа (скрипт из задания)
