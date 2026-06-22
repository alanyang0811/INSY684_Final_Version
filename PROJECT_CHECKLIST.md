# Final Presentation Checklist

| Requirement | Repository evidence |
|---|---|
| Title/team/GitHub/repository | `README.md` title section and final team table |
| Business context and problem | `README.md` business context and stakeholder sections |
| Product objective and stakeholder | `README.md` product objective section |
| Dataset overview and data quality | `README.md`, `notebooks/RFM.ipynb`, `project_pipeline.md` |
| Feature engineering and leakage controls | `src/feature_engineering.py`, `tests/test_feature_engineering.py`, `notebooks/RFM.ipynb`, `project_pipeline.md` |
| Customer segmentation results | `README.md`, `notebooks/RFM.ipynb`, `rfm_action_matrix_part6.csv` |
| Modeling approach, expanded model tournament, tuning, and experiment tracking | `src/train.py`, `notebooks/RFM.ipynb`, `rfm_experiment_log.csv`, `reports/experiment_log.csv` after training |
| Model performance results | `README.md`, `rfm_experiment_log.csv` |
| Explainability and business insights | `notebooks/part_6_explainability_business_action.ipynb`, `rfm_feature_importance_part6.csv`, `README.md` |
| Fairness/ethics and limitations | `notebooks/part_7_fairness_ethics_validity.ipynb`, `rfm_fairness_slice_part7.csv`, `README.md` |
| Production architecture: batch scoring/API/MLflow/Docker/CI/Cloud Run | `src/predict.py`, `src/app.py`, `src/train.py`, `Dockerfile`, `.github/workflows/ci.yml`, `cloudbuild.yaml`, `deploy/` |
| Drift monitoring and retraining plan | `notebooks/part_9_monitoring_drift_retraining.ipynb`, `rfm_drift_report_part9.csv`, `rfm_monitoring_summary_part9.csv`, `README.md` |
| Conclusion and next steps | `README.md` limitations and next steps |

## Submission Readiness

- [x] Existing notebooks retained.
- [x] README rewritten as a complete project overview.
- [x] Reusable `src/` scripts added.
- [x] Requirements file added.
- [x] `pyproject.toml` added for `uv`, Ruff, pytest, and `ty` configuration.
- [x] `uv.lock` generated and verified with `uv lock --check`.
- [x] Runtime-only `requirements-runtime.txt` exported from `uv.lock` for Docker serving.
- [x] Runtime-only imports verified with `uv run --no-dev --no-group train python -c ...`.
- [x] Dockerfile added for the FastAPI app.
- [x] Dockerfile installs only runtime dependencies, copies `src/`, dashboard templates/static assets, generated dashboard CSV summaries, and the model, runs as non-root, and defines a health check.
- [x] GitHub Actions CI added to install dependencies with `uv`, run Ruff, run `ty`, run tests, and build the Docker image.
- [x] Ruff and `ty` pass locally via `uv run ruff check src tests` and `uv run ty check src tests`.
- [x] Simple pytest suite added.
- [x] Checklist maps repository artifacts to presentation requirements.
- [x] `.gitignore` excludes raw data, virtual environment files, generated model/report artifacts, and MLflow runs.
- [x] Time-based cutoff feature engineering and future-horizon churn labels implemented in `src/feature_engineering.py`.
- [x] `src/train.py` defaults to rolling cutoff validation and excludes leakage-prone full-history snapshot fields.
- [x] Randomized hyperparameter tuning implemented for logistic regression, random forest, ExtraTrees, XGBoost, and LightGBM.
- [x] Expanded model tournament added to `src/train.py` and `notebooks/RFM.ipynb` with ExtraTrees, XGBoost, and LightGBM alongside the original baselines.
- [x] MLflow logging now records params, metrics, feature list, validation metadata, model signature, and model artifact when enabled.
- [x] Advanced topics table added to `README.md` to distinguish implemented evidence from out-of-scope extensions.
- [x] Cloud Run deployment config added with `cloudbuild.yaml`, `deploy/cloud-run-service.yaml`, and `deploy/README.md`.
- [x] GitFlow, quality gates, model promotion, scheduling, and retraining workflow documented in `docs/mlops_workflow.md`.
- [x] `uv run python -m src.train --output-dir models` completed and regenerated model/report/MLflow summary artifacts.
- [x] `uv run pytest` passes in the locked environment.
- [x] Add final team member names, student IDs, and GitHub IDs.
- [ ] Before GitHub submission, keep raw `data/*.csv`, `.venv/`, and `mlruns/` out of the committed repo. Keep `models/churn_model.joblib` and lightweight `reports/` artifacts as evidence.
