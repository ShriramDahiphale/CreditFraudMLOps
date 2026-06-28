import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import FEATURE_COLUMNS


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("scaled_numeric", RobustScaler(), FEATURE_COLUMNS),
        ],
        remainder="drop",
    )


def coerce_feature_frame(payload: dict) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in payload]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    return pd.DataFrame([{column: payload[column] for column in FEATURE_COLUMNS}])


def build_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )

