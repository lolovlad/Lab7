# Лабораторная работа №7 (Вариант 7)

Реализация варианта **Federated Learning** для сети больниц:
- оркестрация в Docker Compose;
- federated framework: **Flower (`flwr`)**;
- модель: `LogisticRegression`;
- данные: `load_diabetes` -> `hospital_A.csv` и `hospital_B.csv`;
- privacy by design: на сервер уходят только веса, не сырые данные;
- дополнительный guardrail: сервер отклоняет обновления с некорректной размерностью векторов.

## Требования

- Python 3.11+
- Poetry 2.3.2 (или совместимая 2.x)
- Docker Desktop

## Установка (Poetry)

```powershell
cd D:\pythonProdgect\Lab7
poetry install
```

## Подготовка офлайн-зависимостей для Docker (air-gapped)

```powershell
poetry run python -m scripts.prepare_wheelhouse
```

После команды должны появиться:
- `cache/requirements.lock.txt`
- wheel-файлы в `cache/wheels/`

`Dockerfile.fl` устанавливает зависимости только через `--no-index --find-links=/wheels`.

## Проверка соответствия варианту 7

### 1) Подготовка данных (Air-gap friendly)

```powershell
poetry run python -m scripts.prepare_hospital_data
```

После этого должны появиться файлы:
- `data/hospital_A.csv`
- `data/hospital_B.csv`

### 2) Проверка guardrail и юнит-тестов

```powershell
poetry run pytest
```

Ключевые тесты:
- `tests/test_federated_guardrail.py`
- `tests/test_model.py` (если `models/model_v1.pkl` отсутствует, тест сам вызовет `scripts.train`).

### 3) Запуск федеративного контура (3 сервиса)

```powershell
docker compose up --build
```

Ожидаемая архитектура сервисов:
- `server` (порт `8080`)
- `client_1` (читает `hospital_A.csv`)
- `client_2` (читает `hospital_B.csv`)

### 4) Проверка логов

```powershell
docker compose ps
docker compose logs server
docker compose logs client_1
docker compose logs client_2
```

В логах должно быть видно:
- подключение 2 клиентов;
- раунд `FedAvg`;
- финальная оценка (accuracy/loss);
- отсутствие передачи сырых табличных данных.

## Самостоятельная проверка лабораторной (чек-лист)

Ниже минимальный сценарий, по которому преподаватель или вы сами можете проверить лабораторную с нуля.

### Шаг A. Установка и подготовка

```powershell
cd D:\pythonProdgect\Lab7
poetry install
poetry run python -m scripts.prepare_wheelhouse
poetry run python -m scripts.prepare_hospital_data
```

Проверьте, что есть оба файла:
- `data/hospital_A.csv`
- `data/hospital_B.csv`

### Шаг B. Проверка guardrail и тестов

```powershell
poetry run pytest
```

Ожидаемо: тесты проходят без ошибок, включая `tests/test_federated_guardrail.py`.

### Шаг C. Полный запуск в Docker

```powershell
docker compose up --build -d
docker compose ps
```

Ожидаемо:
- сервис `server` в состоянии `running/healthy`;
- сервисы `client_1` и `client_2` стартуют и выполняют federated-раунд.

### Шаг D. Проверка результата обучения

```powershell
docker compose logs server
docker compose logs client_1
docker compose logs client_2
```

Что должно быть в логах:
- у `server`: запуск Flower server, раунды `ROUND 1..N`, `aggregate_fit`, итог `SUMMARY`;
- у `client_1` и `client_2`: получение `train/evaluate` и отправка ответа (`Sent reply`).

### Шаг E. Остановка стенда

```powershell
docker compose down
```

## Где в проекте реализованы требования

- **FL сервер (FedAvg + guardrail):** `src/presentation/fl_server.py`
- **FL клиенты (NumPyClient):** `src/presentation/fl_client.py`
- **Подготовка CSV больниц:** `scripts/prepare_hospital_data.py`
- **Подготовка офлайн wheelhouse:** `scripts/prepare_wheelhouse.py`
- **Оркестрация на 3 контейнера:** `docker-compose.yml`
- **Poetry-зависимости:** `pyproject.toml`
- **Тесты guardrail:** `tests/test_federated_guardrail.py`

## C4 Container (упрощенно)

```mermaid
flowchart LR
    A[client_1 Hospital A] -->|coef/intercept only| B[Flower server]
    C[client_2 Hospital B] -->|coef/intercept only| B
    B --> D[(Global parameters FedAvg)]
```

## Структура

```text
src/
  domain/
  application/
  infrastructure/
  presentation/
scripts/
tests/
data/
models/
docker-compose.yml
Dockerfile.fl
```

