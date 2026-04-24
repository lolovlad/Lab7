from __future__ import annotations

import subprocess
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    wheelhouse = root / "cache" / "wheels"
    wheelhouse.mkdir(parents=True, exist_ok=True)

    export_file = root / "cache" / "requirements.lock.txt"
    freeze = subprocess.run(
        ["poetry", "run", "python", "-m", "pip", "freeze"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = []
    for line in freeze.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Exclude editable/local project entries from offline requirements.
        if stripped.startswith("-e "):
            continue
        if "lab7_federated_learning" in stripped:
            continue
        lines.append(stripped)
    export_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "poetry",
            "run",
            "python",
            "-m",
            "pip",
            "download",
            "-r",
            str(export_file),
            "-d",
            str(wheelhouse),
            "--only-binary=:all:",
            "--platform",
            "manylinux2014_x86_64",
            "--python-version",
            "311",
            "--implementation",
            "cp",
        ],
        cwd=root,
        check=True,
    )
    print(f"Wheelhouse prepared: {wheelhouse}")


if __name__ == "__main__":
    main()
