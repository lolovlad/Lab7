from __future__ import annotations

import os
from pathlib import Path

import joblib


class FileModelRepository:
    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._current_pointer = self._models_dir / "current_model.pkl"

    def load_current(self) -> object:
        if not self._current_pointer.exists():
            raise FileNotFoundError(
                "current_model.pkl does not exist. Run scripts/train.py first."
            )
        return joblib.load(self._current_pointer)

    def save_candidate(self, model: object, target_name: str) -> str:
        target_path = self._models_dir / target_name
        joblib.dump(model, target_path)
        return str(target_path)

    def activate(self, model_path: str) -> None:
        target = Path(model_path)
        if not target.exists():
            raise FileNotFoundError(f"Model path does not exist: {target}")

        if self._current_pointer.exists() or self._current_pointer.is_symlink():
            self._current_pointer.unlink()

        # Symlink is required by variant, fallback to copy only if OS policy blocks symlink creation.
        try:
            os.symlink(target.name, self._current_pointer)
        except OSError:
            joblib.dump(joblib.load(target), self._current_pointer)

