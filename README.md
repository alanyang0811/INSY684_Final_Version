# INSY684 Enterprise Data Science Final Project: E-Commerce Churn Prediction and RFM Segmentation

## Project Overview

This project analyzes e-commerce customer behavior from 2020 to 2026 to identify churn risk, describe actionable customer segments, and outline a lightweight production path for retention scoring. The repository keeps the original notebook analysis while adding reusable Python scripts, tests, a FastAPI scoring endpoint, and Docker support.

## Business Context

Retention teams need a practical way to decide which customers should receive win-back messages, personalized offers, service recovery, or loyalty outreach. The dataset contains customer profile information, transaction history, session behavior, product/category signals, and an explicit churn target. The business problem is not just to predict churn, but to turn churn risk into a prioritized retention action plan.

## Stakeholder and Product Objective

**Primary stakeholder:** marketing, retention, customer success, or product growth lead.

**Product objective:** produce customer-level churn scores and segment labels that help the business prioritize outreach. The model should support two operating modes:

- Broad campaign: use a lower threshold when outreach is inexpensive and recall matters.
- Focused campaign: use a higher threshold when incentive budget or support capacity is limited.

The model is a decision-support tool. It should be validated with future campaign response or holdout data before claiming causal retention impact.

## Dataset Description

Dataset source: Kaggle dataset `meruvakodandasuraj/e-commerce-customer-behavior-and-sales-20202026`.

Raw Kaggle CSVs should be placed in `data/` for local reproduction only. The `data/` folder is ignored by `.gitignore` so raw data is not committed to GitHub.

Core files used by the notebooks:

| Table | Rows | Columns | Role |
|---|---:|---:|---|
| `orders.csv` | 25,000 | 28 | Transaction, RFM, session, delivery, payment, device, and product/category behavior |
| `customers.csv` | 8,000 | 20 | Customer profile table and explicit `churned` target |
| `product_summary.csv` | 140 | 9 | Supporting product/category context |
| `monthly_revenue.csv` | 75 | 10 | Supporting revenue trend context |

Data quality highlights from the executed notebook:

- Orders date range: 2020-01-01 to 2026-03-30.
- Unique customers in `orders.csv`: 7,663.
- Unique customers in `customers.csv`: 8,000.
- Duplicate order rows: 0.
- Duplicate customer rows: 0.
- Customer churn rate: 8.94%.
- Largest missingness issue: `orders.customer_rating`, about 63% missing.

## Repository Structure

```text
.
|-- .github/workflows/ci.yml
|-- project_pipeline.md
|-- pipeline_snippets.md
|-- rfm_*.csv
|-- data/                  # local only; raw Kaggle files are ignored
|-- notebooks/             # executed analysis notebooks
|-- models/                # selected model artifact retained for grading/deployment
|-- reports/               # lightweight generated metrics/metadata retained
|-- templates/             # FastAPI/Jinja2 dashboard templates
|-- static/                # dashboard CSS and JavaScript
|-- src/
|   |-- dashboard_data.py
|   |-- data_preprocessing.py
|   |-- feature_engineering.py
|   |-- train.py
|   |-- predict.py
|   `-- app.py
|-- tests/
|-- pyproject.toml
|-- uv.lock
|-- requirements.txt
|-- requirements-runtime.txt
|-- .dockerignore
|-- Dockerfile
|-- cloudbuild.yaml
|-- deploy/
|-- docs/
`-- PROJECT_CHECKLIST.md
```

The repository is organized for GitHub submission: local environments, raw Kaggle files, MLflow run internals, caches, and zip exports are ignored. The generated `rfm_*.csv` summaries are kept because the FastAPI dashboard reads them directly and they provide lightweight presentation evidence.

## How to Reproduce the Analysis

1. Create the project environment with `uv`.

```bash
uv sync --all-groups
```

Fallback without `uv`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Provide the dataset.

Extract or copy the Kaggle CSV files into `data/`:

```bash
mkdir -p data
# data/orders.csv
# data/customers.csv
# data/product_summary.csv
# data/monthly_revenue.csv
```

Alternatively, set `DATA_DIR` to any folder containing `orders.csv` and `customers.csv`, or allow `kagglehub` to download the dataset during training.

3. Train the reusable model pipeline with the default leakage-safe rolling cutoff validation.

```bash
python -m src.train --data-dir data --output-dir models
```

This builds an earlier training snapshot and a later validation snapshot. Features use only orders observed on or before each cutoff; labels are rebuilt from future purchase inactivity over a 90-day horizon. The script trains a dummy majority baseline plus tuned logistic regression, random forest, ExtraTrees, XGBoost, and LightGBM candidates. Results are written to `reports/experiment_log.csv`, MLflow runs are created when MLflow is available, and the best model is saved to `models/churn_model.joblib`.

Optional training variants:

```bash
# Legacy random customer split for comparison only
python -m src.train --data-dir data --validation-strategy random

# Faster smoke test without tuning or MLflow
python -m src.train --data-dir data --no-tuning --no-mlflow

# Explicit rolling-origin dates
python -m src.train --data-dir data --train-cutoff-date 2025-10-01 --test-cutoff-date 2025-12-30
```

4. Score customer-level records.

```bash
python src/predict.py --input customer_features.csv --output reports/predictions.csv
```

5. Run the API.

```bash
uvicorn src.app:app --reload
```

Then open the dashboard at `http://127.0.0.1:8000/` or send records to `POST /predict`.

## Run FastAPI Dashboard

Install the project dependencies and start the FastAPI app:

```bash
pip install -r requirements.txt
uvicorn src.app:app --reload
```

Open:

```bash
http://127.0.0.1:8000/
```

The dashboard is served by FastAPI with Jinja2 templates, CSS, and lightweight JavaScript/Plotly charts. It uses generated result CSVs such as `rfm_experiment_log.csv`, `rfm_feature_importance_part6.csv`, `rfm_action_matrix_part6.csv`, `rfm_fairness_slice_part7.csv`, `rfm_drift_report_part9.csv`, and `rfm_monitoring_summary_part9.csv`. It does not require raw Kaggle CSV files to run; if a generated summary CSV is missing, the dashboard shows a friendly warning instead of failing.

The same app preserves the ML API:

- `GET /health`
- `POST /predict`
- `GET /api/performance`
- `GET /api/feature-importance`
- `GET /api/fairness`
- `GET /api/drift`
- `GET /api/monitoring-summary`

6. Run tests.

```bash
uv run pytest
```

## Reproducibility Check

Expected local check after installing dependencies and placing the Kaggle CSVs in `data/`:

```bash
uv run python -m src.train --data-dir data --output-dir models
uv run pytest
```

Generated artifacts:

- `models/churn_model.joblib`
- `reports/experiment_log.csv`
- `reports/best_model_metrics.json`
- `reports/feature_columns.json`
- `reports/training_metadata.json`
- `reports/mlflow_run_summary.json` when MLflow logging succeeds

The saved artifact contains the fitted scikit-learn pipeline, feature list, selected threshold, validation strategy, cutoff metadata, and best-model metrics. The FastAPI app loads the same artifact through `src.app`.

Latest notebook metrics remain the presentation evidence for the executed analysis run:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random forest | 0.906 | 0.440 | 0.184 | 0.260 | 0.736 | 0.302 |
| XGBoost | 0.911 | 0.500 | 0.084 | 0.144 | 0.733 | 0.280 |
| LightGBM | 0.884 | 0.343 | 0.324 | 0.333 | 0.719 | 0.288 |
| Logistic regression | 0.641 | 0.147 | 0.626 | 0.238 | 0.687 | 0.208 |
| Dummy majority | 0.911 | 0.000 | 0.000 | 0.000 | 0.500 | 0.090 |

The regenerated script metrics can vary across scikit-learn versions and cutoff choices. In the production script, `reports/training_metadata.json` records the actual validation strategy and cutoff dates used for the run.

## Leakage-Safe Validation

The reusable training path now supports a rolling-origin validation design:

- `src/feature_engineering.py` accepts `feature_cutoff_date` and uses only orders on or before that date for model features.
- When `label_horizon_days` is provided, `churned` is rebuilt as a forward-looking inactivity label based on whether the customer places an order after the cutoff through the horizon end.
- `src/train.py` defaults to `--validation-strategy time`, infers train/test cutoffs from the order date range, trains on the earlier snapshot, and validates on the later snapshot.
- Leakage-prone customer snapshot fields such as full-history spend, total orders, recency, preferences, and segment labels are excluded from the time-safe model feature list.

This does not replace the original notebook results; it strengthens the production script so the grader can see a leakage-controlled implementation path in addition to the presentation analysis.

## Model Results Summary

The original RFM notebook keeps the presentation-friendly 75/25 stratified customer split results. The modeling cell now also includes ExtraTrees, XGBoost, and LightGBM so the notebook can be rerun for an expanded comparison in the same analysis flow.

For imbalanced churn evaluation, the notebook reports `pr_auc` explicitly, where PR-AUC is computed with `average_precision_score`, and adds lift/gain analysis for the promoted implementation model. The generated evidence files are `rfm_experiment_log.csv`, `rfm_smote_experiment_log.csv`, `rfm_implementation_model_selection.csv`, `rfm_tuning_cv_results.csv`, `rfm_tuned_implementation_comparison.csv`, `rfm_lift_gain.csv`, and `rfm_segmentation_comparison.csv`. In the refreshed notebook run, the selected implementation candidate is `original_random_forest` with ROC-AUC 0.740, PR-AUC 0.301, F1 0.389, recall 0.497, and top-decile lift 3.74x; targeting the top 30% captures 63.7% of observed churners. A 12-trial `RandomizedSearchCV` fine-tuning pass was run on that selected Random Forest pipeline and refit by PR-AUC. The tuned candidate did not improve the selected metrics on the untouched test fold, so the final implementation remains `original_random_forest`. The SMOTE XGBoost model remains a useful tradeoff reference because it has higher PR-AUC but much lower default-threshold recall.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random forest | 0.860 | 0.319 | 0.497 | 0.389 | 0.740 | 0.301 |
| XGBoost | 0.910 | 0.500 | 0.078 | 0.135 | 0.728 | 0.275 |
| LightGBM | 0.887 | 0.357 | 0.335 | 0.346 | 0.723 | 0.271 |
| ExtraTrees | 0.909 | 0.375 | 0.034 | 0.062 | 0.715 | 0.225 |
| Logistic regression | 0.656 | 0.155 | 0.637 | 0.249 | 0.678 | 0.206 |
| Dummy majority | 0.911 | 0.000 | 0.000 | 0.000 | 0.500 | 0.090 |

The SMOTE sensitivity run keeps the original imbalanced test fold, so its metrics are comparable to the original-training table:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost + SMOTE | 0.916 | 0.647 | 0.123 | 0.207 | 0.735 | 0.312 |
| LightGBM + SMOTE | 0.909 | 0.467 | 0.117 | 0.188 | 0.721 | 0.264 |
| Random forest + SMOTE | 0.913 | 0.833 | 0.028 | 0.054 | 0.720 | 0.297 |
| ExtraTrees + SMOTE | 0.911 | 1.000 | 0.006 | 0.011 | 0.675 | 0.189 |
| Logistic regression + SMOTE | 0.657 | 0.148 | 0.598 | 0.238 | 0.666 | 0.204 |

The selected implementation model was then fine-tuned and evaluated on the same untouched test fold:

| Candidate | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `original_random_forest` | Selected before tuning | 0.860 | 0.319 | 0.497 | 0.389 | 0.740 | 0.301 |
| `tuned_original_random_forest` | RandomizedSearchCV refit by PR-AUC | 0.864 | 0.323 | 0.475 | 0.385 | 0.737 | 0.299 |

The reusable production script is the leakage-safer evidence path. In the refreshed rolling-cutoff run saved to `reports/experiment_log.csv`, all non-dummy candidates were tuned with `RandomizedSearchCV`. Model selection uses ROC-AUC first, then PR-AUC and F1.

| Model | Tuned | ROC-AUC | PR-AUC | F1 | Recall | Precision |
|---|---|---:|---:|---:|---:|---:|
| Logistic regression | Yes | 0.523 | 0.885 | 0.679 | 0.551 | 0.886 |
| ExtraTrees | Yes | 0.510 | 0.883 | 0.931 | 0.988 | 0.880 |
| XGBoost | Yes | 0.510 | 0.882 | 0.936 | 0.999 | 0.880 |
| LightGBM | Yes | 0.501 | 0.880 | 0.916 | 0.955 | 0.880 |
| Dummy majority | No | 0.500 | 0.880 | 0.936 | 1.000 | 0.880 |
| Random forest | Yes | 0.496 | 0.879 | 0.879 | 0.877 | 0.880 |

On the stricter rolling label, Random Forest is no longer the strongest candidate; logistic regression wins narrowly by ROC-AUC, while ExtraTrees and XGBoost also outperform Random Forest on ROC-AUC. The modest separation from the dummy baseline is an important limitation: before production use, the churn definition should be validated with business stakeholders and ideally checked against campaign response data.

## Segmentation Summary

The RFM notebook now compares KMeans, Gaussian Mixture Models, Agglomerative Clustering, UMAP + KMeans, and DBSCAN over the same RFM, purchase, session, return, wishlist, review, and order-aggregate features. UMAP is treated as nonlinear dimensionality reduction paired with KMeans, not as a standalone clustering model. The comparison is saved in `rfm_segmentation_comparison.csv` and `docs/rfm_segmentation_comparison.csv`.

| Method | Variant | Clusters | Noise % | Silhouette | Davies-Bouldin | Churn Rate Range | Business Use |
|---|---|---:|---:|---:|---:|---:|---|
| UMAP + KMeans | k=6 | 6 | 0.0% | 0.433 | 0.712 | 5.3 pp | Selected downstream segmentation; best valid metric separation |
| UMAP + KMeans | k=5 | 5 | 0.0% | 0.420 | 0.759 | 4.7 pp | Strong nonlinear separation |
| UMAP + KMeans | k=7 | 7 | 0.0% | 0.410 | 0.789 | 5.5 pp | Strong nonlinear separation, but more fragmented |
| UMAP + KMeans | k=8 | 8 | 0.0% | 0.409 | 0.800 | 8.9 pp | Strong nonlinear separation, but less compact for business use |
| UMAP + KMeans | k=3 | 3 | 0.0% | 0.346 | 0.973 | 3.4 pp | Nonlinear comparison at same segment count |
| KMeans | k=3 | 3 | 0.0% | 0.159 | 1.864 | 3.0 pp | Stable centroid baseline; easiest to explain and deploy |
| Agglomerative | clusters=2 | 2 | 0.0% | 0.121 | 2.586 | 1.3 pp | Hierarchical comparison |
| Gaussian Mixture | components=2 | 2 | 0.0% | 0.105 | 3.080 | 1.4 pp | Soft probabilistic-cluster comparison |
| DBSCAN | eps=1.5, min_samples=25 | 2 | 85.3% | 0.334 | 0.998 | 0.4 pp | Not retained because too many customers are labeled noise |

Because UMAP + KMeans `k=6` has the strongest silhouette score among business-valid candidates, the notebook now uses it as the downstream customer segmentation. KMeans `k=3` remains in the comparison as a simpler centroid baseline, but it is no longer the selected grouping used for customer labels or model features.

| Segment ID | Segment | Customers | Churn Rate | Avg Recency | Avg Orders | Avg Spend | Business Interpretation |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | High-risk low-value light customers | 1,734 | 11.6% | 65.4 | 9.1 | $712 | Highest-risk group; prioritize scalable retention outreach |
| 4 | High-risk low-value light customers S4 | 1,523 | 9.6% | 61.0 | 10.9 | $869 | High-risk, low-value group; use low-cost win-back nudges |
| 2 | Moderate-risk mid-value regular customers S2 | 1,767 | 8.7% | 59.2 | 12.6 | $1,147 | Mid-risk group; test targeted engagement offers |
| 1 | Moderate-risk mid-value regular customers | 1,134 | 8.3% | 56.0 | 14.5 | $1,129 | Mid-risk group; maintain engagement and monitor recency |
| 5 | Lower-risk high-value frequent customers S5 | 333 | 7.8% | 56.5 | 15.5 | $1,208 | Lower-risk group; protect with loyalty and cross-sell |
| 3 | Lower-risk high-value frequent customers | 1,509 | 6.3% | 55.4 | 37.2 | $4,111 | Lowest-risk/highest-value group; prioritize relationship-building |

## Explainability and Business Actions

Top churn drivers from the random forest feature importance output:

| Rank | Feature | Importance | Business Use |
|---:|---|---:|---|
| 1 | `days_since_last_purchase` | 0.104 | Trigger win-back outreach as purchase recency rises |
| 2 | `total_orders` | 0.083 | Separate regular buyers from low-engagement customers |
| 3 | `total_spend_usd` | 0.058 | Prioritize higher-value customers for retention budget |
| 4 | `observed_recency_days` | 0.039 | Reinforce recency-based intervention timing |
| 5 | `registration_age_days` | 0.037 | Adjust messaging by customer lifecycle stage |

Recommended operating thresholds from the notebook:

| Campaign Type | Threshold | Flagged Rate | Precision | Recall |
|---|---:|---:|---:|---:|
| Broad campaign | 0.30 | 28.1% | 19.6% | 61.5% |
| Focused campaign | 0.50 | 14.0% | 31.9% | 49.7% |

## Fairness, Ethics, Drift, and Limitations

Fairness analysis slices performance by gender, age group, and country. The current notebook reports subgroup differences in flagged rate, precision, recall, false positive rate, and false negative rate. These results should be reviewed before using the score to allocate discounts, support time, or other benefits.

Drift monitoring compares baseline and current feature distributions. The current monitoring summary flags `churn_score` drift for review, while country, recency, engagement, revenue, age, spend, and order-count drift are low. The retraining plan should trigger review when monitored features show medium/high PSI, flagged-rate deltas move materially, segment mix shifts, or campaign response data indicates performance decay.

Main limitations:

- The original notebook uses the explicit static churn label; the reusable training script adds a time-window label, but the business should still confirm the official churn definition before production use.
- The analysis is predictive, not causal. A/B testing or uplift modeling is needed to prove retention actions work.
- `customer_rating` has high missingness.
- Product and monthly revenue tables are useful context but are not joined into the customer-level model because they are not customer-grain tables.
- The API expects customer-level model features. Raw orders should first be transformed with `src/feature_engineering.py`.

## Production Architecture

The repository now includes a minimal production path:

- Batch training: `src/train.py`
- Batch scoring: `src/predict.py`
- API scoring: `src/app.py`
- Experiment tracking: `src/train.py` logs model parameters, metrics, feature lists, validation metadata, model signatures, and model artifacts to MLflow when enabled
- Container runtime: `Dockerfile`, `.dockerignore`, and locked runtime-only `requirements-runtime.txt`
- Tests: `tests/`
- Dependency management: `pyproject.toml` with `uv sync --all-groups`
- Quality gates: Ruff linting, `ty` type checks, pytest, and Docker build in `.github/workflows/ci.yml`
- Cloud deployment configuration: `cloudbuild.yaml`, `deploy/cloud-run-service.yaml`, and `deploy/README.md` for a proposed Google Cloud Run deployment
- Model promotion workflow: `docs/mlops_workflow.md`

Docker example:

```bash
docker build -t insy684-churn .
docker run -p 8000:8000 -e MODEL_PATH=models/churn_model.joblib insy684-churn
```

Train the model before starting the container, or mount a trained `models/churn_model.joblib` artifact into the image/container.


## Quality Gates And GitFlow

The repository now includes explicit engineering quality gates aligned with the criteria screenshots:

```bash
uv sync --all-groups
uv run ruff check src tests
uv run ty check src tests
uv run pytest
uv run python -m src.train --data-dir data --output-dir models --no-mlflow
```

`.github/workflows/ci.yml` runs the same checks in CI and then builds the Docker image. `docs/mlops_workflow.md` documents the intended GitFlow branch strategy (`main`, `develop`, `feature/*`, and optional `release/*`) plus model promotion rules.


## Runtime Dependency Contract

The project now separates package concerns:

- `pyproject.toml` project dependencies are the API/runtime dependencies.
- XGBoost and LightGBM are intentionally included in runtime because the saved model artifact may contain either estimator. If the promoted model is fixed to a lighter estimator, those packages can be moved back to the training group to slim the image.
- `train` dependency group contains training and experiment tooling such as KaggleHub, matplotlib, seaborn, UMAP, and MLflow.
- `dev` dependency group contains pytest, Ruff, and `ty`.
- `requirements-runtime.txt` is exported from `uv.lock` with `uv export --frozen --no-dev --no-group train --no-hashes` and is the only dependency file used by Docker.
- `requirements.txt` remains a broad pip fallback for local/course environments that do not use `uv`.

This means the production API image does not install test, lint, type-check, notebook, Kaggle download, or MLflow tracking packages.

## Cloud Deployment

Cloud Run deployment configuration is included in:

- `cloudbuild.yaml`: builds the Docker image, pushes it to Artifact Registry, and is configured to deploy the Cloud Run service.
- `deploy/cloud-run-service.yaml`: declarative Cloud Run service manifest.
- `deploy/README.md`: one-time Google Cloud setup, build/deploy command, and `/health` smoke test.

Model packaging contract: train the model first so `models/churn_model.joblib` exists, then build/deploy. The image installs only `requirements-runtime.txt`, copies `src/`, `templates/`, `static/`, generated `rfm_*.csv` dashboard summaries, and the model artifact, runs as a non-root user, and keeps raw data/training reports outside the container.

```bash
uv run python -m src.train --data-dir data --output-dir models

gcloud builds submit \
  --config cloudbuild.yaml \
  --substitutions _REGION=us-central1,_REPOSITORY=insy684,_SERVICE=insy684-churn-api
```
## Course Topic Coverage

| Topic | Status | Evidence or rationale |
|---|---|---|
| Business framing and stakeholder objective | Implemented | `README.md`, `project_pipeline.md` |
| Data quality and feature engineering | Implemented | `notebooks/RFM.ipynb`, `src/feature_engineering.py`, tests |
| Leakage-safe validation | Implemented in reusable script | `src/train.py`, `src/feature_engineering.py`, `tests/test_feature_engineering.py` |
| Hyperparameter tuning and model tournament | Implemented | `RandomizedSearchCV` compares logistic regression, random forest, ExtraTrees, XGBoost, and LightGBM in `src/train.py`; `notebooks/RFM.ipynb` includes the same expanded candidates |
| Experiment tracking | Implemented | MLflow logging in `src/train.py`; exported run summary after training |
| Explainability, fairness, and drift | Implemented | Parts 6, 7, and 9 notebooks plus exported `rfm_*.csv` files |
| FastAPI, Docker, CI/CD, and Cloud Run config | Implemented/configured | `src/app.py`, `templates/`, `static/`, `Dockerfile`, `.github/workflows/ci.yml`, `cloudbuild.yaml`, `deploy/` |
| Entity embeddings | Out of scope | No high-cardinality entity sequence or deep model is needed for this tabular customer-grain baseline |
| Semi-supervised self-training | Out of scope | The dataset already has customer labels; no separate unlabeled production pool is available |
| Causal inference/uplift modeling | Out of scope for this submission | Requires campaign treatment and outcome data; current project makes predictive, not causal, claims |
| Spark/Kafka | Architecture extension only | Included as snippets/pipeline notes, not claimed as part of the working local pipeline |
| Cloud deployment | Configured/proposed, not verified as deployed | Cloud Run build/deploy config in `cloudbuild.yaml`, `deploy/cloud-run-service.yaml`, and `deploy/README.md` |

## Team Members

| Name | Student ID | GitHub ID |
|---|---:|---:|
| Richard Pan | 261280763 | 166249034 |
| Alan Yang | 261279365 | 188615975 |
