# RFM Churn Project Pipeline

This file integrates the working analysis notebook, the course-material review, and the reusable pipeline snippets into one project workflow.

Source artifacts:

- [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb): executed project notebook for data profiling, customer-level feature engineering, segmentation, churn modeling, thresholding, explainability, and business interpretation.
- [`content_review_summary.md`](content_review_summary.md): curriculum-derived requirements for business framing, data quality, leakage control, modeling, explainability, fairness, security, MLOps, drift, and final presentation evidence.
- [`pipeline_snippets.md`](pipeline_snippets.md): reusable implementation patterns for splits, preprocessing, model tracking, threshold selection, explainability, fairness slicing, security checks, drift reports, tests, serving, Docker, and CI.
- [`rfm_experiment_log.csv`](rfm_experiment_log.csv): exported model experiment comparison from the current notebook run.

## 1. Pipeline Objective

The project objective is to identify customer segments and churn-risk patterns from e-commerce customer and order behavior, then convert those findings into a leakage-aware, explainable, and production-ready churn-risk scoring pipeline.

The revised notebook answers three core business questions:

- What customer segments exist, and which segments have the highest churn risk?
- Can purchase, RFM, session, and demographic behavior predict which customers are likely to churn?
- Which features explain churn most strongly, and how can the business act on them?

Current modeling stance:

- `customers.csv` provides the explicit target, `churned`.
- `orders.csv` provides observed purchase, RFM, session, return, payment, device, product, and category behavior.
- `product_summary.csv` and `monthly_revenue.csv` are loaded and summarized as supporting business context, but they are not forced into the customer-level model because their grains are product/month rather than customer.
- The notebook is useful for retention prioritization, and the reusable training script adds a future outcome window through rolling cutoff validation. The project still should not claim causal retention impact without campaign experiment data.

## 2. Current Notebook Data Design

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 4.

The notebook loads all four tabular files explicitly from `tabular_files`:

```python
data_path = tabular_files[0]
orders_df = load_table(data_path)

data_path = tabular_files[1]
customers_df = load_table(data_path)

data_path = tabular_files[2]
product_summary_df = load_table(data_path)

data_path = tabular_files[3]
monthly_revenue_df = load_table(data_path)
```

Loaded table inventory:

| Table | File | Rows | Columns | Pipeline role |
|---|---|---:|---:|---|
| `orders_df` | `orders.csv` | 25,000 | 28 | Primary transaction/RFM table |
| `customers_df` | `customers.csv` | 8,000 | 20 | Customer profile and explicit churn target |
| `product_summary_df` | `product_summary.csv` | 140 | 9 | Supporting product/category context |
| `monthly_revenue_df` | `monthly_revenue.csv` | 75 | 10 | Supporting revenue trend context |

Data quality summary from the executed notebook:

| Check | Current result |
|---|---|
| Orders date range | 2020-01-01 to 2026-03-30 |
| Unique customers in `orders.csv` | 7,663 |
| Unique customers in `customers.csv` | 8,000 |
| Duplicate order rows | 0 |
| Duplicate customer rows | 0 |
| Explicit churn target | `customers.churned` |
| Customer churn rate | 8.94% |
| Largest missingness issue | `orders.customer_rating`, about 63% missing |

The customer modeling table contains **8,000 customers x 44 columns** before model selection. The notebook starts from **39 candidate feature columns** and the final preprocessing/modeling pipeline uses **41 transformed model features**.

## 3. Current Notebook Results

### Segmentation

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 6.

The notebook uses KMeans over RFM, purchase, session, return, wishlist, review, and observed order-aggregate features. The selected value is **k=3** based on the highest silhouette score among k=2 through k=8.

| Segment | Customers | Churn rate | Avg recency | Avg orders | Avg spend | Business interpretation |
|---|---:|---:|---:|---:|---:|---|
| At-risk regular buyers | 3,431 | 9.7% | 60.0 | 11.9 | $1,032 | Highest-risk segment; prioritize scalable retention nudges |
| Low-engagement value seekers | 3,322 | 8.9% | 59.4 | 11.8 | $990 | Moderate-risk segment; use lower-cost engagement and offer tests |
| High-value loyal customers | 1,247 | 6.7% | 58.9 | 41.9 | $4,523 | Lowest-risk segment; protect with loyalty, cross-sell, and relationship-building |

### Model Comparison

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 7. The experiment log is saved to [`rfm_experiment_log.csv`](rfm_experiment_log.csv).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Random forest | 0.906 | 0.440 | 0.184 | 0.260 | 0.736 | 0.302 |
| Logistic regression | 0.642 | 0.147 | 0.626 | 0.238 | 0.687 | 0.208 |
| Dummy majority | 0.910 | 0.000 | 0.000 | 0.000 | 0.500 | 0.089 |

Important interpretation:

- Accuracy is not the right success metric by itself because churn is imbalanced at about 9%.
- The dummy model has the highest accuracy, but it predicts no churners and therefore has zero recall.
- Random forest is the strongest model by ROC-AUC and average precision.
- Logistic regression catches more churners at the default threshold, but with much lower precision.

### Threshold Guidance

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 8.

| Campaign type | Threshold | Flagged rate | Precision | Recall | Recommended use |
|---|---:|---:|---:|---:|---|
| Broad campaign | 0.30 | 15.6% | 29.5% | 51.4% | Use when outreach is inexpensive and the goal is to reach more potential churners |
| Focused campaign | 0.50 | 3.8% | 44.0% | 18.4% | Use when outreach capacity or incentive budget is limited |

### Top Churn Drivers

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 8.

| Rank | Feature | Importance | Business interpretation |
|---:|---|---:|---|
| 1 | `days_since_last_purchase` | 0.104 | Recency is the strongest churn signal; trigger win-back outreach as recency rises |
| 2 | `total_orders` | 0.083 | Order frequency helps separate regular buyers from lower-engagement customers |
| 3 | `total_spend_usd` | 0.058 | Retention budget should consider expected customer value |
| 4 | `observed_recency_days` | 0.039 | Observed order history reinforces recency-based risk |
| 5 | `registration_age_days` | 0.037 | Customer lifecycle stage contributes to risk |
| 6 | `avg_order_value_usd` | 0.037 | Order value supports prioritization and incentive sizing |
| 7 | `reviews_given` | 0.035 | Engagement and feedback behavior help explain churn risk |
| 8 | `avg_session_minutes` | 0.034 | Session behavior can guide personalization and nudges |
| 9 | `observed_avg_order_value` | 0.033 | Observed order value summarizes transaction behavior |
| 10 | `observed_revenue` | 0.033 | Historical spend supports value-based retention decisions |

Business action summary:

- Prioritize **At-risk regular buyers** for scalable win-back and retention outreach.
- Use **recency triggers** from `days_since_last_purchase` and `observed_recency_days`.
- Use **value signals** such as `total_spend_usd`, `total_orders`, and average order value to size incentives.
- Use **engagement signals** such as sessions, reviews, wishlist activity, and pages viewed to personalize outreach.
- Protect **High-value loyal customers** with loyalty and cross-sell programs rather than generic churn discounts.

## 4. End-To-End Project Pipeline

### Stage 0. Business Framing

Source: [`content_review_summary.md`](content_review_summary.md), `Enterprise Data Science.pdf`

Define the business decision before training models:

- Stakeholder: retention, marketing, customer success, or product growth owner.
- Decision: which customers should receive retention intervention.
- Action: reminder, offer, support outreach, loyalty/cross-sell, or no action.
- Outcome: repeat purchase, reactivation, reduced churn, improved customer lifetime value.
- Hypothesis: customers with stale purchase recency, weaker engagement, lower purchase frequency, or lower value are more likely to churn.

Deliverables:

- Business objective statement in `README.md`
- Decision owner and action matrix
- Hypothesis and null hypothesis
- Definition of churn from `customers.churned`
- Assumptions and limitations, especially that prediction does not prove retention causality

### Stage 1. Data Ingestion And Data Quality

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 4.

Current notebook responsibilities:

- Download or locate the Kaggle dataset.
- Normalize column names.
- Load all four tabular files using `tabular_files[0]` through `tabular_files[3]`.
- Profile table grain, row counts, column counts, missingness, uniqueness, duplicate rows, date range, and target availability.
- Use `orders.csv` and `customers.csv` as the primary analysis tables.
- Use `product_summary.csv` and `monthly_revenue.csv` as supporting product, category, return-rate, rating, and revenue-trend context.

Recommended hardening from [`pipeline_snippets.md`](pipeline_snippets.md):

- Add a data contract test from **Snippet 14. Data And Model Tests With Pytest**.
- Add required-column checks for `customer_id`, `order_id`, `order_date`, `total_amount_usd`, `quantity`, and `churned`.
- Save the raw data profile under `reports/data_quality/`.
- Version the data source or record the Kaggle dataset version.

Quality gates:

- No duplicate order rows or duplicate customer rows.
- Customer id and order date are not null.
- Churn target exists and is binary.
- Date range is plausible.
- Amount and quantity are non-negative.
- Missingness is documented before feature engineering.

### Stage 2. Feature Engineering And Leakage Controls

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 5.

Current customer-level design:

- Aggregate `orders.csv` to customer grain.
- Join the order aggregates to `customers.csv`.
- Use `customers.churned` as the target.
- Derive features such as observed order count, observed revenue, observed average order value, observed recency, observed tenure, category diversity, product diversity, return rate, session behavior, payment/device preference, and delivery/discount behavior.
- Retain customer profile features such as country, age, gender, membership tier, acquisition channel, preferred device/category/payment method, reviews, wishlist items, and registration-age features.

Current leakage controls:

- Excludes `customer_id` as an identifier.
- Excludes raw timestamp columns after deriving numeric age/recency/tenure features.
- Excludes `churned` from model features.
- Keeps the model table at customer grain.
- Avoids joining product/month summary tables directly into the model because they do not share customer grain.

Recommended snippets:

- **Snippet 1. Leakage-Safe Train/Validation/Test Split**
- **Snippet 2. Feature Engineering With Train-Only Fit**
- **Snippet 3. Sklearn Preprocessing And Model Pipeline**
- **Snippet 12. Causal/Uplift Framing Guardrail**

Quality gates:

- All transformations that learn statistics are fit on training data only.
- Target engineering is documented separately from feature engineering.
- Any time-dependent features are checked against the target timing.
- Product and monthly context tables are joined only if a valid customer-level mapping is created.

### Stage 3. Customer Segmentation

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 6.

Current approach:

- Uses RFM, customer profile, purchase, session, return, wishlist, review, and observed order-aggregate features for KMeans clustering.
- Tests `k=2` through `k=8`.
- Selects **k=3** by highest silhouette score.
- Labels clusters as:
  - `At-risk regular buyers`
  - `Low-engagement value seekers`
  - `High-value loyal customers`

Recommended snippets:

- **Snippet 10. Unsupervised Clustering And Anomaly Checks**
- **Snippet 9. Feature Selection And Dimensionality Reduction**

Quality gates:

- Report silhouette score and segment sizes.
- Profile segments by RFM metrics and business behavior.
- Avoid treating clusters as causal explanations.
- Use clusters as decision-support groups and model features only after leakage review.

### Stage 4. Modeling And Experiment Tracking

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 7.

Current approach:

- Baseline: `DummyClassifier`
- Candidate 1: logistic regression with balanced class weights
- Candidate 2: random forest with balanced class weights
- Preprocessing: numeric imputation/scaling and categorical imputation/one-hot encoding
- Experiment log: [`rfm_experiment_log.csv`](rfm_experiment_log.csv)

Current selection:

- Best model by ROC-AUC/F1 sorting: **random forest**
- Training customers: **6,000**
- Test customers: **2,000**
- Transformed model features: **41**
- Train positive rate: **8.93%**
- Test positive rate: **8.95%**

Implemented production upgrade in `src/train.py`:

- Keep the CSV run log for easy grading and presentation review.
- Log parameters, metrics, artifacts, feature list, validation metadata, and model signature through MLflow when enabled.
- Store the selected model in `models/churn_model.joblib` for batch scoring and API serving.
- Add validation-set tuning before final test reporting.

Recommended snippets:

- **Snippet 5. Hyperparameter Tuning With MLflow Tracking**
- **Snippet 6. Evaluation Report**
- **Snippet 14. Data And Model Tests With Pytest**

Quality gates:

- Compare every model to a business-readable baseline.
- Separate validation tuning from final test evaluation.
- Persist model parameters and feature list.
- Validate that the target definition represents future churn before production deployment.

### Stage 5. Performance Evaluation And Thresholding

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 8.

Current results:

- Random forest improves meaningfully over the dummy baseline by ROC-AUC and average precision.
- Accuracy alone is misleading because the dummy model reaches 91.0% accuracy by predicting no churners.
- Default threshold 0.50 is more precise but misses many churners.
- Threshold 0.30 is better for broad outreach because it reaches more likely churners.

Recommended snippets:

- **Snippet 6. Evaluation Report**
- **Snippet 7. Threshold Selection By Business Cost**
- **Snippet 7A. Precision Target Tuning**

Quality gates:

- Choose threshold from validation or business-cost analysis, not from the test set.
- Report confusion matrix, precision, recall, F1, ROC-AUC, average precision, and flagged rate.
- Present false-positive and false-negative business consequences.
- Map thresholds to campaign capacity and incentive cost.

### Stage 6. Explainability And Business Action

Implemented in [`notebooks/RFM.ipynb`](notebooks/RFM.ipynb), Step 8 checklist answers.

Current insight:

- Recency, frequency, spend, order value, registration age, review activity, and session behavior explain churn most strongly.
- `At-risk regular buyers` have the highest observed churn rate.
- `High-value loyal customers` have the lowest observed churn rate but the highest value, so they should receive protection and relationship-building rather than generic rescue offers.

Business action:

- Use recency-triggered win-back messaging.
- Prioritize higher-value at-risk customers when incentives are expensive.
- Use low-cost nudges for moderate-risk customers.
- Route review/return-related risk to service recovery or feedback programs.
- Monitor campaign response before assuming model-driven outreach reduces churn.

Recommended snippets:

- **Snippet 8. Feature Importance And Explainability Starter**
- **Snippet 8A. Explainability Report Pack**

Quality gates:

- Report global feature importance.
- Add local examples for high-risk, low-risk, false-positive, and false-negative customers.
- Avoid causal claims unless an experiment or uplift model is added.

### Stage 7. Fairness, Ethics, And Validity

Required by [`content_review_summary.md`](content_review_summary.md). Implemented in the Part 7 notebook and exported fairness slice CSV, with refresh recommended after any target-definition change.

Current status:

- Available subgroup fields include age, gender, country, membership tier, acquisition channel, preferred device, preferred payment method, and preferred category.
- These fields support subgroup performance and flagged-rate review.
- `notebooks/part_7_fairness_ethics_validity.ipynb` and `rfm_fairness_slice_part7.csv` provide the current fairness slice evidence.
- The original churn target is explicit; the reusable script also supports a future-horizon inactivity label through `feature_cutoff_date` and `label_horizon_days`.

Recommended snippets:

- **Snippet 8B. Fairness And Bias Slice Report**
- **Snippet 12. Causal/Uplift Framing Guardrail**

Quality gates:

- Report precision, recall, false-positive rate, false-negative rate, and flagged rate by available subgroup fields.
- State which protected attributes are available, unavailable, used, or excluded.
- Document whether features are excluded for fairness or privacy reasons.
- Add a validity warning when predictive scores are used to justify business interventions.

### Stage 8. Production Architecture

Required by [`content_review_summary.md`](content_review_summary.md). Not yet implemented in the notebook.

Target architecture:

1. Batch ingest raw orders and customer profiles.
2. Validate schema and quality.
3. Build a customer-level feature table.
4. Score customers on a schedule.
5. Save scores to a retention action table.
6. Serve scores through an API if real-time lookup is needed.
7. Track model versions and scoring runs.
8. Monitor drift, outcomes, and campaign response.

Recommended snippets:

- **Snippet 15. Batch Feature Build With Spark** for scalable feature jobs.
- **Snippet 17. FastAPI Scoring Service** for online scoring.
- **Snippet 18. Dockerfile For Serving** for containerization.
- **Snippet 19. Docker Compose With MLflow And API** for local MLOps stack.
- **Snippet 20. GitHub Actions CI** for test/lint/build automation.
- **Snippet 21. Minimal Project Commands For README** for reproducible project operations.

Quality gates:

- API validates request schema.
- Model artifact path is fixed and not user-controlled.
- Training and serving use the same feature schema.
- Docker build is reproducible.
- CI runs tests before model or API changes are merged.

### Stage 9. Monitoring, Drift, And Retraining

Required by [`content_review_summary.md`](content_review_summary.md). Not yet implemented in the current notebook.

Monitoring plan:

- Feature drift: compare current scored customers against training customers.
- Prediction drift: monitor score distribution and flagged rate.
- Target drift: compare observed churn outcomes when labels arrive.
- Segment drift: monitor size and risk changes for `At-risk regular buyers`, `Low-engagement value seekers`, and `High-value loyal customers`.
- Performance drift: refresh precision, recall, ROC-AUC, and average precision when future labels become available.
- Campaign drift: monitor whether retention response decays over time.

Recommended snippets:

- **Snippet 13. Drift Report: KS For Numeric, Chi-Square For Categorical**
- **Snippet 14. Data And Model Tests With Pytest**

Retraining triggers:

- Significant feature drift on recency, frequency, monetary, session, review, or return behavior.
- Score distribution changes sharply from training baseline.
- Segment mix changes materially.
- Business campaign response decays.
- Performance drops below agreed precision/recall target.

### Stage 10. Security And Adversarial Risk

Required by [`content_review_summary.md`](content_review_summary.md). Not yet implemented in the current notebook.

Security controls:

- Validate all scoring inputs.
- Reject missing, extra, impossible, or negative fields.
- Avoid logging raw customer payloads.
- Pin dependencies and scan for vulnerabilities.
- Protect model artifact paths and registry credentials.
- Monitor poisoning or evasion-like feature shifts.

Recommended snippets:

- **Snippet 8C. ML Security And Adversarial Risk Checklist**
- **Snippet 17. FastAPI Scoring Service**
- **Snippet 18. Dockerfile For Serving**
- **Snippet 20. GitHub Actions CI**

Quality gates:

- Authentication and authorization are defined before production use.
- Request schema validation is enforced.
- Sensitive data handling is documented.
- Incident response includes rollback to the previous model.

## 5. Recommended Repository Structure

The current project is notebook-first. To align with the content review and pipeline snippets, refactor reusable logic into modules:

```text
.
|-- README.md
|-- configs/
|   `-- train.yaml
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|   `-- RFM.ipynb
|-- docs/
|   |-- content_review_summary.md
|   |-- pipeline_snippets.md
|   |-- project_pipeline.md
|   `-- rfm_experiment_log.csv
|-- reports/
|   |-- data_quality/
|   |-- evaluation/
|   |-- explainability/
|   |-- fairness/
|   `-- drift/
|-- src/
|   |-- data/
|   |-- features/
|   |-- models/
|   |-- monitoring/
|   `-- serve/
|-- tests/
|-- Dockerfile
`-- requirements.txt
```

## 6. Minimal Execution Path

Notebook path:

```bash
jupyter notebook notebooks/RFM.ipynb
```

Productionized path to build next:

```bash
# Create environment
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train and log model
python -m src.models.train --config configs/train.yaml

# Evaluate held-out test set
python -m src.models.evaluate --model artifacts/model.joblib --split test

# Serve model
uvicorn src.serve.app:app --host 0.0.0.0 --port 8000

# Run tests
pytest -q
```

## 7. Final Presentation Evidence Map

Use this mapping to build the final deck:

| Presentation section | Evidence source |
|---|---|
| Big picture | Pipeline objective and business framing |
| Context | Dataset overview from `notebooks/RFM.ipynb`, Step 4 |
| Hypothesis | Churn-risk hypothesis using explicit `customers.churned` target |
| Data | Four-file inventory, data quality table, missingness profile, date range, customer/order counts |
| Preparation | Customer-level order aggregation, customer join, feature table, and leakage audit from Step 5 |
| Segmentation | KMeans k-selection, segment profiles, and PCA visualization from Step 6 |
| Model | Experiment comparison from Step 7 and `rfm_experiment_log.csv` |
| Results | Classification report, threshold table, model comparison, and segment-level risk from Step 8 |
| Explainability | Feature importance and business interpretation from Step 8 |
| Fairness and ethics | Add subgroup/proxy slice report before final submission |
| Production and security | Use Docker/API/CI/security snippets as implementation plan |
| Threats to validity | Static churn label definition, non-causal interpretation, threshold/campaign cost assumptions |
| Conclusions | Random forest is best by ROC-AUC/AP; broad threshold is better for recall, focused threshold is better for precision |
| Lessons and next steps | Refactor notebook outputs into modules, regenerate artifacts with the raw data, and validate business impact with campaign outcomes |

## 8. Gaps To Close

Before final submission or deployment:

- Document the official business definition and timing of `customers.churned`.
- Re-run the rolling cutoff training path with the raw Kaggle CSVs and archive the generated `reports/` outputs.
- Add a separate threshold-tuning validation fold before final test reporting if this becomes a deployed campaign model.
- Add a real MLflow registry or cloud artifact store if the model is promoted beyond a local course deliverable.
- Refresh subgroup/fairness slice reports after changing the production training target.
- Add security and schema validation for scoring.
- Add drift monitoring for RFM features, scores, segment mix, and delayed labels.
- Add tests for data contracts, feature transformations, and minimum model quality.
- Move reusable notebook logic into `src/` modules.
- Add Docker, serving API, and CI after the feature schema is stabilized.
