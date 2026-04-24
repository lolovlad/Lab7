from __future__ import annotations

from pathlib import Path
from typing import cast
import os

import flwr as fl
import numpy as np
from flwr.common import NDArrays, ndarrays_to_parameters
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg


EXPECTED_FEATURES = 10


class GuardedFedAvg(FedAvg):
    """FedAvg with a guardrail against oversized vectors."""

    def aggregate_fit(self, server_round, results, failures):
        valid_results = []
        for client, fit_res in results:
            ndarrays = fl.common.parameters_to_ndarrays(fit_res.parameters)
            if not self._is_valid_update(ndarrays):
                print(
                    f"[GUARDRAIL] Rejected update from {client.cid}: invalid weight structure "
                    f"(expected coef len={EXPECTED_FEATURES}, intercept len=1)."
                )
                continue
            valid_results.append((client, fit_res))

        if not valid_results:
            print("[GUARDRAIL] No valid updates to aggregate in this round.")
            return None, {}

        return super().aggregate_fit(server_round, valid_results, failures)

    def _is_valid_update(self, ndarrays: NDArrays) -> bool:
        if len(ndarrays) != 2:
            return False

        coef = np.asarray(ndarrays[0], dtype=np.float64)
        intercept = np.asarray(ndarrays[1], dtype=np.float64)

        if coef.shape != (1, EXPECTED_FEATURES):
            return False
        if intercept.shape != (1,):
            return False
        if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
            return False
        return True


def _initial_parameters() -> fl.common.Parameters:
    coef = np.zeros((1, EXPECTED_FEATURES), dtype=np.float64)
    intercept = np.zeros((1,), dtype=np.float64)
    return ndarrays_to_parameters(cast(NDArrays, [coef, intercept]))


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    (root / "models").mkdir(parents=True, exist_ok=True)

    strategy = GuardedFedAvg(
        fraction_fit=1.0,
        min_fit_clients=2,
        min_available_clients=2,
        initial_parameters=_initial_parameters(),
    )

    rounds = int(os.getenv("FL_NUM_ROUNDS", "3"))
    if rounds < 1:
        raise ValueError("FL_NUM_ROUNDS must be >= 1")
    config = fl.server.ServerConfig(num_rounds=rounds)
    fl.server.start_server(server_address="0.0.0.0:8080", config=config, strategy=strategy)


if __name__ == "__main__":
    main()
