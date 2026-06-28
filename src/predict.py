import joblib

from src.config import MODEL_PATH
from src.features import coerce_feature_frame


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train the model first.")
    return joblib.load(MODEL_PATH)


def predict_transaction(payload: dict, threshold: float = 0.5) -> dict:
    model = load_model()
    features = coerce_feature_frame(payload)
    probability = float(model.predict_proba(features)[:, 1][0])
    prediction = int(probability >= threshold)
    return {
        "is_fraud": bool(prediction),
        "fraud_probability": probability,
        "threshold": threshold,
    }

