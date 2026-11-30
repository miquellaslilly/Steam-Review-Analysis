# Steam-Review-Analysis

Исследование аспектной тональности отзывов Steam с помощью кластеризации и классификации текстов.

## Локальный запуск

Из корня репозитория выполни команды ниже. uv установит Python 3.15.2 при необходимости и возьмёт версии зависимостей из `uv.lock`. `requirements.txt` содержит экспорт этих версий для pip.

```sh
uv sync --locked
uv run --locked steam-absa stages
uv run --locked steam-absa check-config
uv run --locked steam-absa collect
uv run --locked python -m unittest discover -s tests -v
```

| Команда `steam-absa` | Назначение |
|---|---|
| `stages` | Показать команды и связанные карточки ТЗ |
| `check-config` | Проверить конфигурацию и вывести значения |
| `collect`, `audit`, `preprocess` | Собрать отзывы, проверить корпус, очистить и разбить отзывы на фрагменты |
| `export-annotations`, `import-annotations` | Выгрузить выборку и загрузить проверенную разметку |
| `embed`, `cluster`, `train` | Вычислить эмбеддинги, сгруппировать фрагменты и обучить классификаторы |
| `extract`, `evaluate`, `report` | Извлечь объекты и причины, оценить результаты и сформировать отчёт |
| `run` | Запустить весь конвейер |

Команды этапов пока работают как заглушки. Они проверяют конфигурацию и записывают имя этапа, App ID и путь к данным в журнал stderr.

Настройки по умолчанию находятся в `config/config.yaml`. Для исследования выбрана Cyberpunk 2077 (App ID 1091500). Модель `sentence-transformers/all-MiniLM-L6-v2` задана для примера. Для другого файла передай `--config путь` после команды. Относительные пути в конфиге отсчитываются от его каталога. У этапов есть параметры `--app-id` и `--data-dir` для разового переопределения значений.

Результаты проверки Steam API и ссылка на сырой ответ приведены в [записке P1-02](docs/steam-api-p1-02.md).

## Docker Compose

Из корня репозитория запусти тот же CLI в контейнере с помощью Docker и Compose.

```sh
docker compose run --build --rm analysis check-config
docker compose run --rm analysis collect
```

Сервис `analysis` выполняет одну команду. Compose подключает `config/` только для чтения и сохраняет `data/` и `results/` на хосте.

## Архитектура

В `src/steam_absa/` находятся CLI и загрузчик настроек. Каталоги `data/raw/`, `data/processed/`, `data/embeddings/` и `data/annotations/` предназначены для артефактов этапов. Отчёты и метрики сохраняются в `results/`, исследовательские ноутбуки размещаются в `notebooks/`, проверки — в `tests/`.

Требования к модулям, этапам и приёмке приведены в [техническом задании](TechnicalSpecification_RU.md) и [дополнительных указаниях](AdditionalInstructions_RU.md).
