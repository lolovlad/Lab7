from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.domain.entities import PredictionResult


class SklearnDiabetesModel:
    def __init__(self) -> None:
        self._model = LogisticRegression(max_iter=1000, random_state=42)

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        self._model.fit(x_arr, y_arr)

    def get_weights(self) -> tuple[list[float], float]:
        coef = self._model.coef_.ravel().astype(float).tolist()
        intercept = float(self._model.intercept_[0])
        return coef, intercept

    def set_weights(self, coef: Sequence[float], intercept: float) -> None:
        coef_array = np.asarray(coef, dtype=float).reshape(1, -1)
        self._model.coef_ = coef_array
        self._model.intercept_ = np.asarray([intercept], dtype=float)
        self._model.classes_ = np.asarray([0, 1], dtype=int)
        self._model.n_features_in_ = coef_array.shape[1]

    def predict(self, x: Sequence[float]) -> PredictionResult:
        vector = np.asarray([x], dtype=float)
        probability = float(self._model.predict_proba(vector)[0][1])
        predicted_class = int(self._model.predict(vector)[0])
        return PredictionResult(probability=probability, predicted_class=predicted_class)

