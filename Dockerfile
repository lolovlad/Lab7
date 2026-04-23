FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install poetry==1.8.3

COPY pyproject.toml ./
COPY poetry.lock* ./
RUN poetry config virtualenvs.create false && poetry install --no-interaction --no-ansi --no-root

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY docker/entrypoint.sh ./docker/entrypoint.sh
COPY models ./models
COPY README.md ./README.md

RUN chmod +x ./docker/entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["./docker/entrypoint.sh"]

