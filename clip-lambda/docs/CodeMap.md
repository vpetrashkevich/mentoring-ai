# Карта проекта (для нового разработчика)

Прочитать за 2 часа: этот файл (15 мин) → код по списку в конце (60 мин) → запустить тесты (5 мин) → посмотреть поиск вживую.

## Что делает проект

Поиск фотографий по тексту: «замок в Японии» → 5 фотографий из S3. Две части:

1. **Индексация** — каждая фотография превращается в вектор (CLIP) + место съёмки, всё кладётся в S3 Vectors.
2. **Поиск** — текст превращается в вектор тем же CLIP, берутся ближайшие фотографии. Если уверенности нет, Bedrock (Nova Lite) смотрит на кандидатов сам.

Всё работает на AWS (регион eu-north-1). Данные: подборка Google Landmarks v2, 5136 фото в папках `1/`–`5/` (на 29 декабря). Место есть у ~97% фото папок 1, 2, 5 и у ~75% папок 3, 4.

## Папки

| Папка | Роль | Главные файлы |
|---|---|---|
| `common/` | Общее для поиска и индексации | `clip_encoder.py` (единственное место, где считаются векторы), `vector_query.py` (чтение S3 Vectors: `query`, `area_filter`), `vector_store.py` (запись и управление индексом), `image_store.py` (чтение картинок из S3, `LoadedImage`), `area.py` (`Area`: область поиска), `config.py` (только значения переменных окружения), `runtime.py` (`setup_logging`, `require`), `bedrock.py` (единственная дверь к Bedrock), `model_json.py` (JSON из ответа модели), `aws.py` и `credentials.py` (клиенты boto3 и повтор при сбое учётных данных) |
| `search/` | Lambda поиска | `app.py` (HTTP: вход, ответ, ссылки), `service.py` (политика поиска: место, порог, Bedrock), `query.py` (запрос → «что» и «где»), `places.py` («где» → объекты `Area`; страны с заморскими территориями — `country_groups.json`), `fallback.py` (проверка фото в Bedrock), `index.html` (страница) |
| `indexing/` | Индексация | `indexer.py` (Lambda и локальный запуск, оркестрация), `events.py` (разбор уведомлений SQS/S3), `records.py` (запись для индекса), `worker.py` (то же из очереди SQS на ECS), `geotag.py` (где снята фотография: список `SOURCES`) |
| `demo/` | Демо-стенд на ECS | `server.py` (HTTP-обёртка над `app.lambda_handler`), `gateway.py` (Lambda: поднимает и удаляет стенд) |
| `geo/` | Таблица мест для фото из датасета | `enrich_index.py` (строит), `build_labels.py` (разметка GLDv2 для индексатора), `dataset_places.json` (результат), `wikidata.json` (кэш) |
| `gld/` | Общее для скриптов `eval/`, `geo/`, `train/`, `infra/smoke/` | `dataset.py` (разметка GLDv2, ключи фото), `stacks.py` (образ и стеки SageMaker) |
| `eval/` | Оценка качества поиска | `queries.json`, `labels.json`, `eval.py` (подбор порога), `place_eval.py`, `privacy_check.py` |
| `train/` | Дообучение CLIP на SageMaker | `entry.py` (внутри задачи), `run_job.py` (запуск), `prepare_data.py`; запуск как модуль: `python -m train.run_job` |
| `infra/` | CloudFormation и скрипты деплоя | `deploy-lambda.ps1` (образ и обе Lambda), `deploy-ecs.ps1` (воркер, gateway, демо), `deploy-infra.ps1` (SageMaker), `ecs-base.yaml`, `ecs-demo.yaml`, `ecs-gateway.yaml`, `*.yaml` |
| `tests/` | Unit-тесты без AWS и сети | `support.py` (общие подделки), `test_*.py` |
| `docs/` | Документы | `ReportEn.md` / `ReportRu.md` (история и решения), `TestCases.md`, `Refactoring.md`, `Review.md` |

Корень репозитория: `.github/workflows/ci.yml` (тесты, cfn-lint, hadolint, сборка образов), `CLAUDE.md` (правила работы с git).

## Путь запроса поиска

```
браузер → Function URL → search/app.py: lambda_handler
  1. app.parse_query             проверка текста (не пустой, до 200 символов)
  2. service.search → query.locate  Bedrock делит запрос на «что» и «где»
                                 ("castle in Japan" → "castle" + "Japan"); без Bedrock — правила
  3. places.areas                «где» → список областей от точной к грубой:
                                 геокодер (Location Service) → ответ модели → без области
  4. vector_query.query          (service.search_in_areas) для первой области, где есть фото: ближайшие к вектору «что»
                                 (фильтр по полям country/region/locality/lat/lon)
  5. service.apply_threshold     порог CONFIDENCE_MIN: каждое фото должно набрать similarity ≥ 0.27
  6. service.verify_with_bedrock если не прошло ни одно — Bedrock смотрит все фото и выбирает
  7. app.presign                 ссылки на S3 на 15 минут, координаты до 3 знаков → JSON-ответ
```

Если место названо, но фото там нет — ответ пустой (поиск «по всему миру» не запускается). Если места в запросе нет — один запрос по всему индексу.

## Путь фотографии при индексации

```
S3 (ObjectCreated) → SQS → indexing/worker.py (ECS; сейчас единственный потребитель)
                           (Lambda clip-indexer с тем же кодом выключена: триггер Disabled)
                           └→ indexer.sqs_handler → index_keys
  image_store.load_images   читает файл, EXIF GPS кладёт в LoadedImage.gps
  clip_encoder.embed_images вектор 512 чисел
  geotag.locate_photo       место, первый успешный источник:
                              1. GPS из EXIF → reverse geocode
                              2. имя файла = id из датасета → geo/dataset_places.json (в S3)
                              3. метаданные объекта S3 «landmark» → поиск места по названию
                              4. разметка GLDv2 (`gld_labels.npz`, строится `geo/build_labels.py`):
                                 id в имени файла → название landmark → поиск места по названию
                              5. Bedrock смотрит на картинку (без EXIF), называет место → поиск по названию
  vector_store.put_vectors  запись: key, vector, metadata
```

Полная индексация папки: `python -m indexing.indexer 5/` (или Lambda с событием `{"prefix": "5/"}`). Повторный запуск безопасен: уже проиндексированное пропускается.

## Текущее состояние (29 декабря 2026)

- Поиск работает на Lambda `clip-lambda-function` (публичный Function URL); индексирует воркер ECS Fargate (0 задач в покое, 0→1 по очереди SQS).
- ECS: `clip-ecs-base`, `clip-ecs-gateway` постоянно (почти бесплатно), демо `clip-ecs-demo` поднимается по запросу и удаляется через 30 минут простоя.
- В бакете ML-данных лежат `geo/dataset_places.json` (таблица мест для первых 3058 фото) и `geo/gld_labels.npz` (разметка GLDv2, строится `geo/build_labels.py`).
- Открытые задачи — в [ReportRu.md](ReportRu.md), раздел 9.

## Что хранится в индексе (S3 Vectors)

`key` — путь к фото в S3. `data` — вектор. `metadata`: `folder`, `model`, `indexed_at` и, если место известно, `lat`, `lon`, `country` (ISO-2), `region`, `locality`, `place`. По этим полям работает фильтр «где».

## Где что менять

| Хочу… | Файл |
|---|---|
| поменять порог уверенности | `CONFIDENCE_MIN` в окружении Lambda, значение подбирать через `eval/eval.py` |
| включить/выключить Bedrock | `FALLBACK_MODEL_ID` (пусто = выключено) |
| добавить источник места фото | `indexing/geotag.py`, функция `locate_photo` |
| поменять разбор «что/где» | `search/query.py`: `_SPLIT`, `split_query`, `_by_rules` |
| добавить переменную окружения | `common/config.py`; обязательные — через `runtime.require(...)` в точке входа |
| поменять, как «где» превращается в фильтр | `search/places.py`: `areas`, `parse_places`; в какой фильтр превращается область — `common/vector_query.py: area_filter`; страны с территориями — `search/country_groups.json` |
| изменить запись в индекс | `indexing/records.py`: `to_record`, `build_records` |

## Все переменные окружения

Определены в `common/config.py`. Обязательные: поиск и индексатор — `BUCKET_NAME`, `VECTOR_BUCKET`, `VECTOR_INDEX`; воркер — `QUEUE_URL`. Остальное имеет значения по умолчанию.

## Как запустить и проверить

```powershell
python -I -m unittest discover -s tests -v     # ~160 тестов, 1 секунда, AWS не нужен
```

Тесты заменяют модель и AWS подделками из `tests/support.py`; сеть в тестах заблокирована. CI (`ci.yml`) делает то же самое плюс проверку шаблонов и Dockerfile.

Деплой (нужны учётные данные AWS): `infra/deploy-lambda.ps1` — образ и обе Lambda; `infra/deploy-ecs.ps1 -Base | -Gateway | -Up | -Down` — ECS; `infra/deploy-infra.ps1` — SageMaker (платный, по часам).

## Порядок чтения кода (≈60 мин)

1. `common/config.py` — какие бывают настройки; `common/area.py` — что такое область.
2. `common/clip_encoder.py`, `common/vector_store.py` — два кирпича.
3. `search/service.py` — `search()` целиком; это сердце поиска (`app.py` — только HTTP).
4. `search/query.py` — `split_query` → `locate`; затем `search/places.py` — `areas`.
5. `search/fallback.py` — короткий.
6. `indexing/indexer.py` — `index_keys`; `indexing/records.py` — `build_records`, `to_record`.
7. `indexing/geotag.py` — `locate_photo`.
8. `tests/test_search.py` — как всё это проверяется.

Остальное (`train/`, `eval/`, `infra/smoke/`, `geo/`, `gld/`) читать только когда придётся менять.

## Словарь

- **CLIP** — модель, которая переводит и текст, и картинку в один и тот же 512-мерный вектор.
- **S3 Vectors** — хранилище векторов AWS с поиском ближайших и фильтром по метаданным.
- **Bedrock / Nova Lite** — облачная языковая модель; здесь делит запрос и смотрит на фото в сомнительных случаях.
- **Location Service (geo-places)** — геокодер AWS: название ↔ координаты.
- **GLDv2** — Google Landmarks v2, источник фотографий.
- **`shortcut:` в комментарии** — осознанное упрощение с указанием предела и момента, когда его надо менять.
