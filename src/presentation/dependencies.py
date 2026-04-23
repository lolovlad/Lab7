from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.application.services import FederatedAggregationService
from src.infrastructure.model_repository import FileModelRepository
from src.infrastructure.sklearn_model import SklearnDiabetesModel


@lru_cache(maxsize=1)
def get_repository() -> FileModelRepository:
    root = Path(__file__).resolve().parents[2]
    return FileModelRepository(root / "models")


@lru_cache(maxsize=1)
def get_aggregator() -> FederatedAggregationService:
    # diabetes dataset has 10 numeric features.
    return FederatedAggregationService(expected_vector_size=10)


def get_model() -> SklearnDiabetesModel:
    repo = get_repository()
    loaded = repo.load_current()
    if not isinstance(loaded, SklearnDiabetesModel):
        raise TypeError("Loaded model has unexpected type.")
    return loaded

