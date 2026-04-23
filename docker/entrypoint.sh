#!/bin/sh
set -e

python -m pytest -q tests/test_model.py
exec uvicorn src.presentation.api:app --host 0.0.0.0 --port 8000

