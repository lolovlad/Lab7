from __future__ import annotations

import subprocess
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    command = ["poetry", "run", "pip-audit"]
    result = subprocess.run(command, cwd=root, check=False)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

