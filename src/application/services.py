from __future__ import annotations

from collections.abc import Sequence

from src.domain.entities import LocalModelUpdate, PredictionResult
from src.domain.interfaces import IDiabetesModel, IFederatedAggregator


class FederatedAggregationService(IFederatedAggregator):
    def __init__(self, expected_vector_size: int) -> None:
        self._expected_vector_size = expected_vector_size

    def aggregate(self, updates: Sequence[LocalModelUpdate]) -> tuple[list[float], float]:
        if not updates:
            raise ValueError("No local updates provided.")

        total_samples = sum(u.sample_count for u in updates)
        if total_samples <= 0:
            raise ValueError("Total sample count must be positive.")

        weighted_coef = [0.0] * self._expected_vector_size
        weighted_intercept = 0.0

        for update in updates:
            self._guardrail(update)
            weight = update.sample_count / total_samples
            for idx, value in enumerate(update.coef):
                weighted_coef[idx] += float(value) * weight
            weighted_intercept += float(update.intercept) * weight

        return weighted_coef, weighted_intercept

    def _guardrail(self, update: LocalModelUpdate) -> None:
        if len(update.coef) != self._expected_vector_size:
            raise ValueError(
                f"Guardrail: invalid weight vector size from hospital '{update.hospital_id}'. "
                f"Expected {self._expected_vector_size}, got {len(update.coef)}."
            )


class PredictionService:
    def __init__(self, model: IDiabetesModel) -> None:
        self._model = model

    def predict(self, features: Sequence[float]) -> PredictionResult:
        if not features:
            raise ValueError("Features are required.")
        return self._model.predict(features)

