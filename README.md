# Credit Card Fraud Detection MLOps Pipeline

End-to-end machine learning project for detecting fraudulent credit card transactions on imbalanced data. The project includes data validation, preprocessing, model training, experiment tracking, evaluation, model packaging, API serving, Docker support, and CI tests.

## Why This Is Resume-Ready

- Handles a realistic imbalanced classification problem.
- Tracks experiments and metrics with MLflow.
- Saves a reusable preprocessing + model pipeline.
- Exposes predictions through a FastAPI service.
- Includes tests, Docker, and GitHub Actions CI.
- Uses production-style project structure instead of notebook-only code.

## Tech Stack

Python, Pandas, Scikit-learn, Imbalanced-learn, MLflow, FastAPI, Docker, Pytest, GitHub Actions

## Dataset

Recommended dataset: [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Place the downloaded file here:

```text
data/raw/creditcard.csv
```

Expected columns:

```text
Time, V1, V2, ..., V28, Amount, Class
```

`Class = 1` means fraud and `Class = 0` means legitimate transaction.

If the dataset is missing, the training script can generate a small synthetic demo dataset so you can still run the pipeline.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/train.py --synthetic-if-missing
python src/evaluate.py
uvicorn src.api:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## API Example

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"Time\": 10, \"Amount\": 149.62, \"V1\": -1.36, \"V2\": -0.07, \"V3\": 2.53, \"V4\": 1.38, \"V5\": -0.33, \"V6\": 0.46, \"V7\": 0.24, \"V8\": 0.10, \"V9\": 0.36, \"V10\": 0.09, \"V11\": -0.55, \"V12\": -0.61, \"V13\": -0.99, \"V14\": -0.31, \"V15\": 1.46, \"V16\": -0.47, \"V17\": 0.20, \"V18\": 0.03, \"V19\": 0.40, \"V20\": 0.25, \"V21\": -0.02, \"V22\": 0.28, \"V23\": -0.11, \"V24\": 0.07, \"V25\": 0.13, \"V26\": -0.19, \"V27\": 0.13, \"V28\": -0.02}"
```

## Project Structure

```text
.
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
├── src/
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── evaluate.py
│   ├── features.py
│   ├── predict.py
│   └── train.py
├── tests/
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Resume Bullets

- Built an end-to-end MLOps pipeline for credit card fraud detection using Scikit-learn, SMOTE, MLflow, and FastAPI.
- Improved fraud detection on imbalanced transaction data using class balancing and threshold-aware evaluation with ROC-AUC, PR-AUC, recall, precision, and F1-score.
- Containerized the inference service with Docker and added CI tests through GitHub Actions for reproducible deployment.

## Interview Talking Points

- Why accuracy is misleading for fraud detection.
- Why recall and PR-AUC matter more than raw accuracy.
- How SMOTE/class imbalance handling changes model behavior.
- Difference between training pipeline and inference pipeline.
- How MLflow helps compare experiments.
- How FastAPI turns a model into a usable service.

## Suggested Final GitHub Description

```text
End-to-end MLOps pipeline for credit card fraud detection with imbalanced ML, MLflow experiment tracking, FastAPI inference, Docker, and CI testing.
```

## Next Improvements

See `PROJECT_ROADMAP.md` for a step-by-step plan to make this project placement-ready.
