from __future__ import annotations

import argparse
from pathlib import Path

import flwr as fl
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hospital-id", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--server-address", default="server:8080")
    return parser.parse_args()


class DiabetesClient(fl.client.NumPyClient):
    def __init__(self, data_path: Path) -> None:
        self._x_train, self._x_test, self._y_train, self._y_test = self._load_data(data_path)
        self._model = LogisticRegression(
            max_iter=1,
            warm_start=True,
            solver="lbfgs",
            random_state=42,
        )
        self._model.fit(self._x_train, self._y_train)

    def _load_data(self, data_path: Path):
        df = pd.read_csv(data_path)
        x = df.drop(columns=["target"]).to_numpy(dtype=float)
        y = df["target"].to_numpy(dtype=int)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
        return x_train, x_test, y_train, y_test

    def get_parameters(self, config):
        return [self._model.coef_, self._model.intercept_]

    def fit(self, parameters, config):
        self._model.coef_ = np.asarray(parameters[0], dtype=np.float64).reshape(1, -1)
        self._model.intercept_ = np.asarray(parameters[1], dtype=np.float64).reshape(1,)
        self._model.classes_ = np.asarray([0, 1], dtype=np.int64)
        self._model.n_features_in_ = self._x_train.shape[1]

        # Warm-start ensures iterative local updates based on global parameters.
        self._model.fit(self._x_train, self._y_train)
        return self.get_parameters(config), len(self._x_train), {}

    def evaluate(self, parameters, config):
        self._model.coef_ = np.asarray(parameters[0], dtype=np.float64)
        self._model.intercept_ = np.asarray(parameters[1], dtype=np.float64)
        self._model.classes_ = np.asarray([0, 1], dtype=np.int64)
        self._model.n_features_in_ = self._x_test.shape[1]

        y_pred = self._model.predict(self._x_test)
        acc = accuracy_score(self._y_test, y_pred)
        loss = float(1.0 - acc)
        return loss, len(self._x_test), {"accuracy": float(acc)}


def main() -> None:
    args = parse_args()
    client = DiabetesClient(Path(args.data_path))
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
