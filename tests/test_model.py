from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pytest

from src.infrastructure.sklearn_model import SklearnDiabetesModel


def _candidate_path() -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--candidate", default="models/model_v1.pkl")
    args, _ = parser.parse_known_args()
    return Path(args.candidate)


@pytest.fixture(scope="module")
def candidate_model() -> SklearnDiabetesModel:
    path = _candidate_path()
    if not path.exists():
        if path.as_posix() == "models/model_v1.pkl":
            from scripts.train import main as train_main

            train_main()
        else:
            raise FileNotFoundError(f"Candidate model not found: {path}")
    model = joblib.load(path)
    if not isinstance(model, SklearnDiabetesModel):
        raise TypeError("Candidate model type is invalid.")
    return model


def test_prediction_format(candidate_model: SklearnDiabetesModel) -> None:
    result = candidate_model.predict([0.0] * 10)
    assert isinstance(result.predicted_class, int)
    assert result.predicted_class in (0, 1)
    assert 0.0 <= result.probability <= 1.0


def test_cold_start(candidate_model: SklearnDiabetesModel) -> None:
    result = candidate_model.predict([0.1] * 10)
    assert 0.0 <= result.probability <= 1.0

