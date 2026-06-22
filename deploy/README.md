# Cloud Run Deployment

This folder contains Cloud Run deployment configuration for the FastAPI churn scoring service.

## Packaging contract

The API container expects a trained model artifact at:

```bash
models/churn_model.joblib
```

Create it before a production-style build:

```bash
uv run python -m src.train --data-dir data --output-dir models
```

The Docker image includes `models/churn_model.joblib` when that file is present locally. Raw CSV files remain outside the image.

## One-time Google Cloud setup

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud artifacts repositories create insy684 \
  --repository-format=docker \
  --location=us-central1 \
  --description="INSY684 churn scoring images"
```

## Build and deploy with Cloud Build

```bash
gcloud builds submit \
  --config cloudbuild.yaml \
  --substitutions _REGION=us-central1,_REPOSITORY=insy684,_SERVICE=insy684-churn-api
```

## Smoke test

```bash
SERVICE_URL=$(gcloud run services describe insy684-churn-api \
  --region=us-central1 \
  --format='value(status.url)')

curl "$SERVICE_URL/health"
```

A healthy service returns `status: ok` and `model_exists: true` after this proposed deployment path is run.
