from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_diabetes()
    df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    df["target"] = (dataset.target > dataset.target.mean()).astype(int)

    hospital_a, hospital_b = train_test_split(
        df,
        test_size=0.5,
        random_state=42,
        stratify=df["target"],
    )

    path_a = data_dir / "hospital_A.csv"
    path_b = data_dir / "hospital_B.csv"
    hospital_a.to_csv(path_a, index=False)
    hospital_b.to_csv(path_b, index=False)

    print(f"Prepared datasets:\n- {path_a}\n- {path_b}")


if __name__ == "__main__":
    main()
