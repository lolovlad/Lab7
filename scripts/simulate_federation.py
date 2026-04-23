from __future__ import annotations

import requests
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.infrastructure.sklearn_model import SklearnDiabetesModel


def _train_local(hospital_id: str, x, y) -> dict[str, object]:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = SklearnDiabetesModel()
    model.fit(x_scaled, y)
    coef, intercept = model.get_weights()
    return {
        "hospital_id": hospital_id,
        "coef": coef,
        "intercept": intercept,
        "sample_count": int(len(x_scaled)),
    }


def main() -> None:
    dataset = load_diabetes()
    x = dataset.data
    y = (dataset.target > dataset.target.mean()).astype(int)

    x_a, x_b, y_a, y_b = train_test_split(
        x, y, test_size=0.5, random_state=42, stratify=y
    )

    updates = [
        _train_local("hospital_A", x_a, y_a),
        _train_local("hospital_B", x_b, y_b),
    ]

    response = requests.post(
        "http://api:8000/aggregate",
        json={"updates": updates},
        timeout=60,
    )
    response.raise_for_status()
    print(response.json())


if __name__ == "__main__":
    main()

