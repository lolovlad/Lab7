from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class PatientFeatures:
    values: Sequence[float]


@dataclass(frozen=True, slots=True)
class LocalModelUpdate:
    hospital_id: str
    coef: Sequence[float]
    intercept: float
    sample_count: int


@dataclass(frozen=True, slots=True)
class PredictionResult:
    probability: float
    predicted_class: int

