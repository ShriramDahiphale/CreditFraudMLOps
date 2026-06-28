from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import FEATURE_COLUMNS
from src.predict import predict_transaction


Transaction = create_model(
    "Transaction",
    __base__=BaseModel,
    __config__=ConfigDict(extra="forbid"),
    **{column: (float, Field(...)) for column in FEATURE_COLUMNS},
)

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Predicts whether a transaction is fraudulent using a trained ML pipeline.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(
    transaction: Transaction,
    threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.5,
) -> dict:
    try:
        return predict_transaction(transaction.model_dump(), threshold=threshold)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

