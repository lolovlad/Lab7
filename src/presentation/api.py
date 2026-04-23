from __future__ import annotations

from fastapi import FastAPI, HTTPException

from src.application.services import PredictionService
from src.domain.entities import LocalModelUpdate
from src.infrastructure.sklearn_model import SklearnDiabetesModel
from src.presentation.dependencies import get_aggregator, get_model, get_repository
from src.presentation.schemas import AggregateRequest, PredictRequest, PredictResponse

app = FastAPI(title="Lab7 Variant7 Federated Aggregator")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/aggregate")
def aggregate(payload: AggregateRequest) -> dict[str, str]:
    aggregator = get_aggregator()
    repository = get_repository()

    updates = [
        LocalModelUpdate(
            hospital_id=item.hospital_id,
            coef=item.coef,
            intercept=item.intercept,
            sample_count=item.sample_count,
        )
        for item in payload.updates
    ]

    try:
        coef, intercept = aggregator.aggregate(updates)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    model = SklearnDiabetesModel()
    model.set_weights(coef=coef, intercept=intercept)
    target_path = repository.save_candidate(model=model, target_name="model_global.pkl")
    repository.activate(target_path)
    return {"status": "global_model_updated"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    try:
        model = get_model()
        service = PredictionService(model=model)
        result = service.predict(payload.features)
    except (ValueError, FileNotFoundError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return PredictResponse(
        probability=result.probability,
        predicted_class=result.predicted_class,
    )

