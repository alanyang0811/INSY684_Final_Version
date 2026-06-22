# GitFlow, Quality Gates, And Model Promotion

## Branch workflow

- `main`: submission-ready branch. CI must pass before merging.
- `develop`: integration branch for feature work.
- `feature/<short-name>`: focused changes such as `feature/cloud-run-deploy` or `feature/model-tuning`.
- `release/<version>`: optional stabilization branch before final submission.

Recommended flow:

```bash
git checkout -b develop
git checkout -b feature/<short-name>
# make changes, run quality gates, open pull request into develop
# merge develop into main only after CI passes
```

## Required quality gates

Run locally before opening a PR:

```bash
uv sync --all-groups
uv run ruff check src tests
uv run ty check src tests
uv run pytest
uv run python -m src.train --data-dir data --output-dir models --no-mlflow
```

CI repeats linting, type checks, tests, and Docker image build.

## Model versioning and promotion

Each training run writes:

- `models/churn_model.joblib`
- `reports/experiment_log.csv`
- `reports/best_model_metrics.json`
- `reports/feature_columns.json`
- `reports/training_metadata.json`
- `reports/mlflow_run_summary.json` when MLflow is enabled

Promotion rule for this course project:

1. Candidate run completes without data-contract errors.
2. Candidate ROC-AUC and PR-AUC are recorded in `reports/experiment_log.csv`.
3. Fairness slice and drift reports are reviewed.
4. The selected `models/churn_model.joblib` is packaged into the Docker image.
5. If the proposed Cloud Run path is used, the deployed service passes a `/health` smoke test.

For a real production system, replace this local promotion rule with an MLflow Model Registry stage transition and an approval record.

## Scheduled scoring and retraining design

The local project does not run a scheduler or bucket ingestion. A production extension could use this architecture:

1. Raw Kaggle-like CSVs land in a cloud storage bucket.
2. A scheduled Cloud Run Job or Cloud Scheduler trigger starts data validation and feature generation.
3. Batch scoring writes predictions to a reporting table or retained CSV artifact.
4. Drift monitoring compares current features/scores against the baseline report.
5. Retraining is triggered when PSI, flagged-rate shift, segment mix, or performance decay crosses the thresholds documented in Part 9.
