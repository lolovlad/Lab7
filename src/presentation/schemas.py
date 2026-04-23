from __future__ import annotations

from pydantic import BaseModel, Field


class ModelUpdateRequest(BaseModel):
    hospital_id: str = Field(min_length=1)
    coef: list[float]
    intercept: float
    sample_count: int = Field(gt=0)


class AggregateRequest(BaseModel):
    updates: list[ModelUpdateRequest]


class PredictRequest(BaseModel):
    features: list[float]


class PredictResponse(BaseModel):
    probability: float
    predicted_class: int

