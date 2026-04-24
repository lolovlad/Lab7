from __future__ import annotations

import numpy as np

from src.presentation.fl_server import GuardedFedAvg


def test_guardrail_accepts_expected_vector_shapes() -> None:
    strategy = GuardedFedAvg()
    valid = [np.zeros((1, 10), dtype=float), np.zeros((1,), dtype=float)]
    assert strategy._is_valid_update(valid) is True


def test_guardrail_rejects_oversized_vector() -> None:
    strategy = GuardedFedAvg()
    invalid = [np.zeros((1, 25), dtype=float), np.zeros((1,), dtype=float)]
    assert strategy._is_valid_update(invalid) is False


def test_guardrail_rejects_invalid_coef_shape() -> None:
    strategy = GuardedFedAvg()
    invalid = [np.zeros((10,), dtype=float), np.zeros((1,), dtype=float)]
    assert strategy._is_valid_update(invalid) is False
