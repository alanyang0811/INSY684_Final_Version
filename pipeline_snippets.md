# Pipeline Snippets

Source folder: `Raw materials/`
Generated: 2026-06-10

These snippets turn the course materials into reusable project patterns. They are intentionally lightweight: copy the relevant block into the repository, then adapt names, paths, metrics, and thresholds to the actual dataset.

Implementation note: this file is a reference bank, not a claim that every snippet is part of the working project pipeline. The implemented production evidence lives in `src/`, `tests/`, `Dockerfile`, `.github/workflows/ci.yml`, and the executed notebooks/CSV exports. Spark, Kafka, semi-supervised learning, causal/uplift modeling, and Docker Compose are included here as extension patterns unless explicitly connected to a working artifact elsewhere in the repository.

## 1. Leakage-Safe Train/Validation/Test Split

Use this before fitting imputers, encoders, scalers, feature selectors, target encoders, dimensionality reducers, or models.

```python
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp,
)

print({
    "train": len(X_train),
    "valid": len(X_valid),
    "test": len(X_test),
})
```

For temporal data, split by date instead of random split.

```python
df_sorted = df.sort_values("event_date")
train_end = "2024-12-31"
valid_end = "2025-03-31"

train = df_sorted[df_sorted["event_date"] <= train_end]
valid = df_sorted[(df_sorted["event_date"] > train_end) & (df_sorted["event_date"] <= valid_end)]
test = df_sorted[df_sorted["event_date"] > valid_end]
```

## 2. Feature Engineering With Train-Only Fit

```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class DateFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, date_columns):
        self.date_columns = date_columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.date_columns:
            dt = pd.to_datetime(X[col], errors="coerce")
            X[f"{col}_year"] = dt.dt.year
            X[f"{col}_month"] = dt.dt.month
            X[f"{col}_dayofweek"] = dt.dt.dayofweek
            X[f"{col}_is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype("int8")
            X = X.drop(columns=[col])
        return X

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns
        self.maps_ = {}

    def fit(self, X, y=None):
        X = X.copy()
        self.maps_ = {
            col: X[col].value_counts(dropna=False).to_dict()
            for col in self.columns
        }
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            X[f"{col}_freq"] = X[col].map(self.maps_[col]).fillna(0)
            X = X.drop(columns=[col])
        return X
```

## 3. Sklearn Preprocessing And Model Pipeline

This pattern covers missing values, missing indicators, categorical encoding, scaling, and a baseline model.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_features = ["age", "income", "tenure"]
categorical_features = ["segment", "region", "channel"]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])

clf = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

clf.fit(X_train, y_train)
valid_proba = clf.predict_proba(X_valid)[:, 1]
valid_pred = (valid_proba >= 0.50).astype(int)

print("valid_auc", roc_auc_score(y_valid, valid_proba))
print(classification_report(y_valid, valid_pred))
```

## 4. SMOTE Imbalanced-Learning Pipeline

Use SMOTE before validation scoring when the positive/rare class is underrepresented. Keep resampling inside the training pipeline so only the training data is oversampled; validation and test must keep the real fraud rate.

Start with partial SMOTE instead of full 1:1 balancing. For this fraud dataset, full balancing may increase recall while creating too many false positives.

```python
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

smote_clf = ImbPipeline([
    ("preprocess", preprocess),
    ("smote", SMOTE(
        sampling_strategy=0.30,   # minority becomes 30% of majority
        k_neighbors=5,
        random_state=RANDOM_STATE,
    )),
    ("model", RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=5,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
])

smote_clf.fit(X_train, y_train)
valid_proba = smote_clf.predict_proba(X_valid)[:, 1]
print("valid_pr_auc", average_precision_score(y_valid, valid_proba))
```

Tune `sampling_strategy` with the same validation precision rule used for the other models:

```python
smote_strategy_grid = [0.15, 0.25, 0.30, 0.40, 0.50]
```

For mixed categorical data, consider `SMOTENC` or a native categorical model such as CatBoost. Do not apply SMOTE before the temporal split, and do not oversample validation or test rows.

## 5. Hyperparameter Tuning With MLflow Tracking

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score
from scipy.stats import loguniform, randint

mlflow.set_experiment("enterprise-data-final-project")

model_pipe = Pipeline([
    ("preprocess", preprocess),
    ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
])

param_dist = {
    "model__learning_rate": loguniform(0.01, 0.2),
    "model__max_leaf_nodes": randint(15, 80),
    "model__min_samples_leaf": randint(10, 80),
    "model__l2_regularization": loguniform(1e-4, 10),
}

search = RandomizedSearchCV(
    estimator=model_pipe,
    param_distributions=param_dist,
    n_iter=30,
    scoring="roc_auc",
    cv=5,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

with mlflow.start_run(run_name="hgb-random-search"):
    search.fit(X_train, y_train)
    valid_proba = search.best_estimator_.predict_proba(X_valid)[:, 1]
    valid_auc = roc_auc_score(y_valid, valid_proba)

    mlflow.log_params(search.best_params_)
    mlflow.log_metric("cv_best_auc", search.best_score_)
    mlflow.log_metric("valid_auc", valid_auc)
    mlflow.sklearn.log_model(search.best_estimator_, artifact_path="model")

print(search.best_params_)
```

## 6. Evaluation Report

```python
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }

best_model = search.best_estimator_
test_proba = best_model.predict_proba(X_test)[:, 1]
print(classification_metrics(y_test, test_proba, threshold=0.5))
```

## 7. Threshold Selection By Business Cost

```python
import numpy as np


def choose_threshold(y_true, proba, fp_cost=1.0, fn_cost=5.0):
    rows = []
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        cost = fp * fp_cost + fn * fn_cost
        rows.append({
            "threshold": threshold,
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "tn": int(tn),
            "cost": float(cost),
        })
    return pd.DataFrame(rows).sort_values("cost").iloc[0]

print(choose_threshold(y_valid, valid_proba, fp_cost=1, fn_cost=10))
```

## 7A. Precision Target Tuning For Fraud Detection

Use this when the business requires a minimum precision, such as precision >= 50%. Treat the precision target as a validation gate, then maximize recall or fraud captured within that gate.

```python
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix


def threshold_table_for_precision(y_true, proba, thresholds=None):
    if thresholds is None:
        thresholds = np.unique(np.quantile(proba, np.linspace(0.50, 0.999, 300)))

    rows = []
    for threshold in thresholds:
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        review_count = tp + fp
        rows.append({
            "threshold": float(threshold),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "precision": tp / max(review_count, 1),
            "recall": tp / max(tp + fn, 1),
            "review_count": int(review_count),
            "review_rate": review_count / len(y_true),
        })
    return pd.DataFrame(rows)


def select_threshold_min_precision(
    y_true,
    proba,
    min_precision=0.50,
    min_review_count=100,
    max_review_rate=None,
):
    table = threshold_table_for_precision(y_true, proba)
    candidates = table[
        (table["precision"] >= min_precision)
        & (table["review_count"] >= min_review_count)
    ].copy()

    if max_review_rate is not None:
        candidates = candidates[candidates["review_rate"] <= max_review_rate]

    if candidates.empty:
        return None, table.sort_values("precision", ascending=False)

    selected = candidates.sort_values(
        ["recall", "precision", "review_count"],
        ascending=[False, False, False],
    ).iloc[0]
    return selected, candidates


def precision_at_k(y_true, proba, k):
    y_true = y_true.reset_index(drop=True)
    order = np.argsort(proba)[::-1][:k]
    return y_true.iloc[order].sum() / max(k, 1)


def evaluate_precision_target(name, model, X_train, y_train, X_valid, y_valid, min_precision=0.50):
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_valid)[:, 1]
    selected, candidates = select_threshold_min_precision(
        y_valid,
        proba,
        min_precision=min_precision,
        min_review_count=100,
    )
    return {
        "model": name,
        "pr_auc": average_precision_score(y_valid, proba),
        "passes_precision_target": selected is not None,
        "threshold": None if selected is None else float(selected["threshold"]),
        "precision": None if selected is None else float(selected["precision"]),
        "recall": None if selected is None else float(selected["recall"]),
        "review_rate": None if selected is None else float(selected["review_rate"]),
    }
```

Example model comparison:

```python
candidate_models = {
    "catboost": cat_model,
    "lightgbm": lgbm_model,
    "xgboost": xgb_model,
    "weighted_hgb": hgb_weighted,
}

results = [
    evaluate_precision_target(name, model, X_train, y_train, X_valid, y_valid, min_precision=0.50)
    for name, model in candidate_models.items()
]

pd.DataFrame(results).sort_values(
    ["passes_precision_target", "recall", "precision"],
    ascending=[False, False, False],
)
```

If no model passes the target, report the best attainable validation precision and reduce the action scope. For example, use 50% precision only for `block_or_step_up`, and use a lower threshold for `manual_review`.

## 8. Feature Importance And Explainability Starter

```python
import pandas as pd

fitted_preprocess = best_model.named_steps["preprocess"]
feature_names = fitted_preprocess.get_feature_names_out()
model = best_model.named_steps["model"]

if hasattr(model, "feature_importances_"):
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(importance.head(20))
```

Optional SHAP starter:

```python
# pip install shap
import shap

X_valid_transformed = best_model.named_steps["preprocess"].transform(X_valid)
explainer = shap.Explainer(best_model.named_steps["model"])
shap_values = explainer(X_valid_transformed)
shap.plots.beeswarm(shap_values, max_display=20)
```

## 8A. Explainability Report Pack

Use this after choosing the final model. Keep global and local explanations separate.

```python
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

X_valid_sample = X_valid.sample(min(5000, len(X_valid)), random_state=RANDOM_STATE)
y_valid_sample = y_valid.loc[X_valid_sample.index]

perm = permutation_importance(
    best_model,
    X_valid_sample,
    y_valid_sample,
    n_repeats=5,
    scoring="average_precision",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

importance = pd.DataFrame({
    "feature": X_valid_sample.columns,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std,
}).sort_values("importance_mean", ascending=False)

print(importance.head(20))
```

Local explanation examples to save for the presentation:

```python
valid_scored = X_valid.copy()
valid_scored["y_true"] = y_valid
valid_scored["score"] = best_model.predict_proba(X_valid)[:, 1]
valid_scored["prediction"] = (valid_scored["score"] >= threshold).astype(int)

examples = {
    "true_positive": valid_scored[(valid_scored.y_true == 1) & (valid_scored.prediction == 1)].head(3),
    "false_positive": valid_scored[(valid_scored.y_true == 0) & (valid_scored.prediction == 1)].head(3),
    "false_negative": valid_scored[(valid_scored.y_true == 1) & (valid_scored.prediction == 0)].head(3),
}
```

## 8B. Fairness And Bias Slice Report

Use available subgroup or proxy fields carefully. If legally protected attributes are unavailable, state that limitation clearly.

```python
from sklearn.metrics import precision_score, recall_score


def fairness_slice_report(frame, y_true, y_pred, scores, group_cols):
    report_rows = []
    base = frame.copy()
    base["y_true"] = y_true
    base["y_pred"] = y_pred
    base["score"] = scores

    for col in group_cols:
        for value, part in base.groupby(col, dropna=False):
            if len(part) < 100:
                continue
            fp = ((part.y_true == 0) & (part.y_pred == 1)).sum()
            tn = ((part.y_true == 0) & (part.y_pred == 0)).sum()
            report_rows.append({
                "group_column": col,
                "group_value": value,
                "n": len(part),
                "fraud_rate": part.y_true.mean(),
                "flag_rate": part.y_pred.mean(),
                "precision": precision_score(part.y_true, part.y_pred, zero_division=0),
                "recall": recall_score(part.y_true, part.y_pred, zero_division=0),
                "false_positive_rate": fp / max(fp + tn, 1),
                "avg_score": part.score.mean(),
            })

    return pd.DataFrame(report_rows).sort_values(
        ["group_column", "false_positive_rate"],
        ascending=[True, False],
    )

fairness_cols = [
    "merchant_category",
    "payment_method",
    "device_type",
    "country",
    "is_international",
    "is_night_transaction",
]

fairness_report = fairness_slice_report(
    X_valid,
    y_valid,
    valid_pred,
    valid_proba,
    fairness_cols,
)
print(fairness_report.head(30))
```

For age-sensitive review, create age bands rather than reporting individual ages:

```python
X_valid_fairness = X_valid.copy()
X_valid_fairness["age_band"] = pd.cut(
    X_valid_fairness["customer_age"],
    bins=[0, 25, 35, 45, 55, 65, 120],
    labels=["under_25", "25_34", "35_44", "45_54", "55_64", "65_plus"],
)
```

## 8C. ML Security And Adversarial Risk Checklist

Use this checklist for the serving API, model artifact, and monitoring plan.

```python
EXPECTED_COLUMNS = set(numeric_features + categorical_features)


def validate_scoring_frame(frame):
    missing = EXPECTED_COLUMNS - set(frame.columns)
    extra = set(frame.columns) - EXPECTED_COLUMNS
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected columns: {sorted(extra)}")
    if "transaction_amount" in frame and (frame["transaction_amount"] < 0).any():
        raise ValueError("transaction_amount must be non-negative")
    return frame
```

Security controls to document:

```text
[ ] API authentication and authorization are defined for production.
[ ] Request schema validation rejects missing, extra, or impossible values.
[ ] Raw financial/PII payloads are not written to logs.
[ ] Model artifact path is fixed and not user-controlled.
[ ] Dependencies are pinned and checked for known vulnerabilities.
[ ] Monitoring flags data poisoning, evasion-like feature shifts, and prediction spikes.
[ ] Incident response includes rollback to the previous model version.
```
## 9. Feature Selection And Dimensionality Reduction

```python
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif

feature_select_model = Pipeline([
    ("preprocess", preprocess),
    ("select", SelectKBest(score_func=mutual_info_classif, k=50)),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

feature_select_model.fit(X_train, y_train)
```

```python
pca_pipe = Pipeline([
    ("preprocess", preprocess),
    ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
])

X_train_pca = pca_pipe.fit_transform(X_train)
X_valid_pca = pca_pipe.transform(X_valid)
print(X_train_pca.shape)
```

## 10. Unsupervised Clustering And Anomaly Checks

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X_train_ready = preprocess.fit_transform(X_train)

scores = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_train_ready)
    scores.append({
        "k": k,
        "inertia": km.inertia_,
        "silhouette": silhouette_score(X_train_ready, labels),
    })

print(pd.DataFrame(scores))
```

```python
from sklearn.ensemble import IsolationForest

iso = IsolationForest(contamination=0.03, random_state=RANDOM_STATE)
anomaly_flag = iso.fit_predict(X_train_ready)
print(pd.Series(anomaly_flag).value_counts())
```

## 11. Semi-Supervised Self-Training Starter

```python
import numpy as np
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.ensemble import RandomForestClassifier

# y_train_partial should contain -1 for unlabeled instances.
base = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
self_train = Pipeline([
    ("preprocess", preprocess),
    ("model", SelfTrainingClassifier(base, threshold=0.90, verbose=True)),
])

self_train.fit(X_train, y_train_partial)
```

## 12. Causal/Uplift Framing Guardrail

Use this note in code comments, README, or the presentation when the model recommends an intervention.

```python
CAUSALITY_NOTE = "This model estimates risk/propensity, not treatment effect. " \
                 "Deployment should be evaluated with an experiment or uplift design " \
                 "before claiming that the recommended action causes the outcome."
```

Optional EconML shape:

```python
# pip install econml
from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

est = LinearDML(
    model_y=RandomForestRegressor(random_state=RANDOM_STATE),
    model_t=RandomForestClassifier(random_state=RANDOM_STATE),
    discrete_treatment=True,
    random_state=RANDOM_STATE,
)

est.fit(Y=outcome, T=treatment, X=effect_modifiers, W=controls)
cate = est.effect(effect_modifiers)
```

## 13. Drift Report: KS For Numeric, Chi-Square For Categorical

```python
from scipy.stats import chi2_contingency, ks_2samp


def numeric_drift(reference, current, columns, alpha=0.05):
    rows = []
    for col in columns:
        ref = reference[col].dropna()
        cur = current[col].dropna()
        stat, p_value = ks_2samp(ref, cur)
        rows.append({
            "feature": col,
            "test": "ks_2samp",
            "statistic": stat,
            "p_value": p_value,
            "drift_flag": p_value < alpha,
        })
    return pd.DataFrame(rows)


def categorical_drift(reference, current, columns, alpha=0.05):
    rows = []
    for col in columns:
        table = pd.concat([
            reference[col].value_counts(dropna=False).rename("reference"),
            current[col].value_counts(dropna=False).rename("current"),
        ], axis=1).fillna(0)
        stat, p_value, _, _ = chi2_contingency(table.T)
        rows.append({
            "feature": col,
            "test": "chi_square",
            "statistic": stat,
            "p_value": p_value,
            "drift_flag": p_value < alpha,
        })
    return pd.DataFrame(rows)

print(numeric_drift(X_train, X_test, numeric_features))
print(categorical_drift(X_train, X_test, categorical_features))
```

## 14. Data And Model Tests With Pytest

```python
# tests/test_data_contract.py
import pandas as pd

REQUIRED_COLUMNS = {"age", "income", "tenure", "segment", "region", "channel", "target"}


def test_required_columns(raw_training_frame: pd.DataFrame):
    assert REQUIRED_COLUMNS.issubset(raw_training_frame.columns)


def test_target_is_binary(raw_training_frame: pd.DataFrame):
    assert set(raw_training_frame["target"].dropna().unique()).issubset({0, 1})
```

```python
# tests/test_model_quality.py
from sklearn.metrics import roc_auc_score


def test_model_auc_above_baseline(trained_model, X_test, y_test):
    proba = trained_model.predict_proba(X_test)[:, 1]
    assert roc_auc_score(y_test, proba) >= 0.70
```

## 15. Batch Feature Build With Spark

```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("enterprise-data-feature-build").getOrCreate()

raw = spark.read.parquet("data/raw/events/")

features = (
    raw
    .withColumn("event_date", F.to_date("event_ts"))
    .groupBy("entity_id")
    .agg(
        F.count("*").alias("event_count"),
        F.max("event_date").alias("last_event_date"),
        F.countDistinct("event_type").alias("event_type_count"),
    )
)

features.write.mode("overwrite").parquet("data/processed/entity_features/")
```

## 16. Kafka Local Operations Cheat Sheet

```bash
# Create a topic
kafka-topics --bootstrap-server localhost:9092 \
  --create --topic model-events --partitions 3 --replication-factor 1

# Describe a topic
kafka-topics --bootstrap-server localhost:9092 \
  --describe --topic model-events

# Produce events from standard input
kafka-console-producer --broker-list localhost:9092 \
  --topic model-events

# Consume from the beginning
kafka-console-consumer --bootstrap-server localhost:9092 \
  --topic model-events --from-beginning

# Check consumer group lag
kafka-consumer-groups --bootstrap-server localhost:9092 \
  --describe --group scoring-service
```

## 17. FastAPI Scoring Service

```python
# src/serve/app.py
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "artifacts/model.joblib"
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Enterprise Data Model API")

class ScoreRequest(BaseModel):
    records: list[dict[str, Any]]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/score")
def score(payload: ScoreRequest):
    X = pd.DataFrame(payload.records)
    proba = model.predict_proba(X)[:, 1]
    return {"scores": proba.tolist()}
```

Run locally:

```bash
uvicorn src.serve.app:app --host 0.0.0.0 --port 8000
```

## 18. Dockerfile For Serving

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000
CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

## 19. Docker Compose With MLflow And API

```yaml
services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:latest
    command: mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root /mlruns
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/mlruns

  api:
    build: .
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
    ports:
      - "8000:8000"
    depends_on:
      - mlflow
```

## 20. GitHub Actions CI

```yaml
name: ci

on:
  push:
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install pytest ruff
      - name: Lint
        run: ruff check .
      - name: Tests
        run: pytest -q
```

## 21. Minimal Project Commands For README

```bash
# Create environment
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train and log model
python -m src.models.train --config configs/train.yaml

# Evaluate held-out test set
python -m src.models.evaluate --model artifacts/model.joblib --split test

# Serve model
uvicorn src.serve.app:app --host 0.0.0.0 --port 8000

# Run tests
pytest -q

# Build image
docker build -t enterprise-data-model:latest .
```

## 22. Presentation Evidence Checklist

Use this checklist when screenshots or tables are needed for the final slides.

```text
[ ] Data source table: source, rows, grain, owner, target relevance
[ ] Data quality table: missingness, duplicates, outliers, feature count before/after
[ ] Split table: train/validation/test counts and percentages
[ ] Baseline metric table
[ ] Tuned model metric table
[ ] Confusion matrix or regression residual plot
[ ] Threshold/cost tradeoff if classification
[ ] Feature importance or SHAP chart
[ ] Fairness/subgroup metric slice where relevant
[ ] MLflow run comparison screenshot or exported run table
[ ] Docker/API screenshot or curl response
[ ] CI test result screenshot
[ ] Drift report or monitoring design
[ ] Threats to validity and limitations
```




