from __future__ import annotations

import argparse
from pathlib import Path

import requests
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.infrastructure.sklearn_model import SklearnDiabetesModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hospital-id", required=True)
    parser.add_argument("--test-size", type=float, default=0.5)
    parser.add_argument("--api-url", default="http://api:8000")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ = Path(__file__).resolve()

    dataset = load_diabetes()
    x = dataset.data
    y = (dataset.target > dataset.target.mean()).astype(int)

    x_hospital, _, y_hospital, _ = train_test_split(
        x, y, test_size=args.test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    x_hospital_scaled = scaler.fit_transform(x_hospital)

    model = SklearnDiabetesModel()
    model.fit(x_hospital_scaled, y_hospital)
    coef, intercept = model.get_weights()

    payload = {
        "updates": [
            {
                "hospital_id": args.hospital_id,
                "coef": coef,
                "intercept": intercept,
                "sample_count": int(len(x_hospital_scaled)),
            }
        ]
    }
    response = requests.post(f"{args.api_url}/aggregate", json=payload, timeout=30)
    response.raise_for_status()
    print(response.json())


if __name__ == "__main__":
    main()

