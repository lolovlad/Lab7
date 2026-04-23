from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.infrastructure.model_repository import FileModelRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blue-Green deploy for model candidate.")
    parser.add_argument("candidate_model", help="Path to candidate model .pkl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    candidate = Path(args.candidate_model).resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Candidate model not found: {candidate}")

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_model.py", f"--candidate={candidate}"],
        cwd=root,
        check=False,
    )
    if result.returncode != 0:
        print("Guardrail blocked deployment: candidate model failed validation.")
        raise SystemExit(result.returncode)

    repo = FileModelRepository(root / "models")
    repo.activate(str(candidate))
    print(f"Deployment successful. Active model -> {candidate.name}")


if __name__ == "__main__":
    main()

