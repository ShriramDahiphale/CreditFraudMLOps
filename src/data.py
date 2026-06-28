import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import (
    FEATURE_COLUMNS,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    ensure_directories,
)


def validate_schema(df: pd.DataFrame) -> None:
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def load_dataset(synthetic_if_missing: bool = False) -> pd.DataFrame:
    if RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH)
        validate_schema(df)
        return df[FEATURE_COLUMNS + [TARGET_COLUMN]]

    if synthetic_if_missing:
        return make_synthetic_dataset()

    raise FileNotFoundError(
        f"Dataset not found at {RAW_DATA_PATH}. "
        "Download creditcard.csv from Kaggle or rerun with --synthetic-if-missing."
    )


def make_synthetic_dataset(rows: int = 5000) -> pd.DataFrame:
    x, y = make_classification(
        n_samples=rows,
        n_features=len(FEATURE_COLUMNS),
        n_informative=10,
        n_redundant=8,
        weights=[0.995, 0.005],
        flip_y=0.001,
        random_state=RANDOM_STATE,
    )
    df = pd.DataFrame(x, columns=FEATURE_COLUMNS)
    df["Time"] = np.abs(df["Time"] * 1000)
    df["Amount"] = np.abs(df["Amount"] * 100)
    df[TARGET_COLUMN] = y
    return df


def create_train_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def save_processed_data(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    ensure_directories()
    x_train.to_csv(PROCESSED_DIR / "x_train.csv", index=False)
    x_test.to_csv(PROCESSED_DIR / "x_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-if-missing", action="store_true")
    args = parser.parse_args()

    df = load_dataset(synthetic_if_missing=args.synthetic_if_missing)
    split = create_train_test_split(df)
    save_processed_data(*split)
    print(f"Saved processed train/test files to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
