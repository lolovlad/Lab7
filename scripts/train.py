from __future__ import annotations

from pathlib import Path

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.infrastructure.model_repository import FileModelRepository
from src.infrastructure.sklearn_model import SklearnDiabetesModel


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    repository = FileModelRepository(root / "models")

    dataset = load_diabetes()
    x = dataset.data
    y = (dataset.target > dataset.target.mean()).astype(int)

    x_train, _, y_train, _ = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    model_v1 = SklearnDiabetesModel()
    model_v1.fit(x_train_scaled, y_train)
    path_v1 = repository.save_candidate(model_v1, "model_v1.pkl")

    model_v2_broken = SklearnDiabetesModel()
    model_v2_broken.set_weights(coef=[0.0] * 10, intercept=-1000.0)
    repository.save_candidate(model_v2_broken, "model_v2_broken.pkl")

    repository.activate(path_v1)
    print("Training complete. Active model -> model_v1.pkl")


if __name__ == "__main__":
    main()

