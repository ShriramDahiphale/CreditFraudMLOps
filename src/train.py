import argparse
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import MODEL_PATH, RANDOM_STATE, ensure_directories
from src.data import create_train_test_split, load_dataset, save_processed_data
from src.features import build_preprocessor


def build_training_pipeline() -> ImbPipeline:
    return ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train(synthetic_if_missing: bool = False) -> dict[str, float]:
    ensure_directories()
    df = load_dataset(synthetic_if_missing=synthetic_if_missing)
    x_train, x_test, y_train, y_test = create_train_test_split(df)
    save_processed_data(x_train, x_test, y_train, y_test)

    pipeline = build_training_pipeline()

    mlflow.set_experiment("credit-card-fraud-detection")
    with mlflow.start_run():
        mlflow.log_params(
            {
                "model": "RandomForestClassifier",
                "sampler": "SMOTE",
                "n_estimators": 200,
                "test_size": 0.2,
            }
        )

        pipeline.fit(x_train, y_train)
        probabilities = pipeline.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        metrics = {
            "roc_auc": roc_auc_score(y_test, probabilities),
            "pr_auc": average_precision_score(y_test, probabilities),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
        }

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

    joblib.dump(pipeline, MODEL_PATH)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-if-missing", action="store_true")
    args = parser.parse_args()

    metrics = train(synthetic_if_missing=args.synthetic_if_missing)
    print(f"Saved trained model to {MODEL_PATH}")
    print(metrics)


if __name__ == "__main__":
    main()
