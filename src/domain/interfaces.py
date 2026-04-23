from __future__ import annotations

from typing import Protocol, Sequence

from src.domain.entities import LocalModelUpdate, PredictionResult


class IGlobalModelRepository(Protocol):
    def load_current(self) -> object:
        raise NotImplementedError

    def save_candidate(self, model: object, target_name: str) -> str:
        raise NotImplementedError

    def activate(self, model_path: str) -> None:
        raise NotImplementedError


class IFederatedAggregator(Protocol):
    def aggregate(self, updates: Sequence[LocalModelUpdate]) -> tuple[Sequence[float], float]:
        raise NotImplementedError


class IDiabetesModel(Protocol):
    def fit(self, x: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        raise NotImplementedError

    def get_weights(self) -> tuple[Sequence[float], float]:
        raise NotImplementedError

    def set_weights(self, coef: Sequence[float], intercept: float) -> None:
        raise NotImplementedError

    def predict(self, x: Sequence[float]) -> PredictionResult:
        raise NotImplementedError

