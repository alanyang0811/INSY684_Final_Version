"""Train leakage-aware churn models with tuning, tracking, and artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data_preprocessing import load_project_tables
from .feature_engineering import TARGET_COLUMN, build_customer_features, get_model_feature_columns

RANDOM_STATE = 42
DEFAULT_HORIZON_DAYS = 90


def _one_hot_encoder() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def _safe_auc(y_true: pd.Series, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def _safe_average_precision(y_true: pd.Series, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(average_precision_score(y_true, y_score))


def _positive_class_scores(fitted_model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    probabilities = fitted_model.predict_proba(x)
    classes = list(getattr(fitted_model, "classes_", []))
    if 1 in classes:
        return probabilities[:, classes.index(1)]
    if probabilities.shape[1] == 1:
        return np.ones(len(x)) if classes and classes[0] == 1 else np.zeros(len(x))
    return probabilities[:, -1]


def _date_iso(value: Any) -> str:
    timestamp: Any = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Expected a valid timestamp, got NaT.")
    return timestamp.strftime("%Y-%m-%d")


def _json_default(value: Any) -> str:
    if isinstance(value, (np.integer, np.floating)):
        return str(value.item())
    return str(value)


def _format_param_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.dumps(value, default=_json_default)[:240]


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_features = x.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in x.columns if col not in numeric_features]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _one_hot_encoder())]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def _classification_metrics(
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    run_id: str,
    model_name: str,
    n_train: int,
    n_features: int,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model": model_name,
        "n_train": int(n_train),
        "n_test": int(len(y_test)),
        "n_features": int(n_features),
        "positive_rate_test": float(y_test.mean()),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": _safe_auc(y_test, y_score),
        "average_precision": _safe_average_precision(y_test, y_score),
    }


def _candidate_specs(random_state: int) -> dict[str, dict[str, Any]]:
    return {
        "dummy_majority": {
            "estimator": DummyClassifier(strategy="most_frequent"),
            "params": None,
            "n_iter": 0,
        },
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
            "params": {
                "model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
                "model__penalty": ["l1", "l2"],
                "model__solver": ["liblinear"],
            },
            "n_iter": 8,
        },
        "random_forest": {
            "estimator": RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "model__n_estimators": [150, 250, 400],
                "model__max_depth": [None, 8, 12, 18],
                "model__min_samples_leaf": [2, 5, 10],
                "model__max_features": ["sqrt", 0.5],
            },
            "n_iter": 8,
        },
        "extra_trees": {
            "estimator": ExtraTreesClassifier(
                n_estimators=400,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [None, 8, 12, 18],
                "model__min_samples_leaf": [2, 5, 10],
                "model__max_features": ["sqrt", 0.5, 0.8],
            },
            "n_iter": 8,
        },
        "xgboost": {
            "estimator": XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "model__n_estimators": [100, 200, 350],
                "model__max_depth": [2, 3, 5],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__subsample": [0.75, 0.9, 1.0],
                "model__colsample_bytree": [0.75, 0.9, 1.0],
                "model__min_child_weight": [1, 5, 10],
                "model__reg_lambda": [1.0, 3.0, 10.0],
            },
            "n_iter": 10,
        },
        "lightgbm": {
            "estimator": LGBMClassifier(
                objective="binary",
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
                verbosity=-1,
            ),
            "params": {
                "model__n_estimators": [100, 200, 350],
                "model__num_leaves": [15, 31, 63],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__subsample": [0.75, 0.9, 1.0],
                "model__colsample_bytree": [0.75, 0.9, 1.0],
                "model__min_child_samples": [10, 20, 50],
                "model__reg_lambda": [0.0, 1.0, 5.0],
            },
            "n_iter": 10,
        },
    }


def _cv_folds(y_train: pd.Series, requested_folds: int) -> int | None:
    class_counts = y_train.value_counts()
    if len(class_counts) < 2:
        return None
    folds = min(int(requested_folds), int(class_counts.min()))
    return folds if folds >= 2 else None


def _fit_candidate(
    name: str,
    estimator: Any,
    param_distributions: dict[str, list[Any]] | None,
    n_iter: int,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    tune_hyperparameters: bool,
    cv_folds: int,
    random_state: int,
) -> tuple[Pipeline, dict[str, Any]]:
    pipeline = Pipeline([("prep", build_preprocessor(x_train)), ("model", estimator)])
    metadata: dict[str, Any] = {"tuned": False, "best_params": {}, "best_cv_score": np.nan}
    folds = _cv_folds(y_train, cv_folds)

    if tune_hyperparameters and param_distributions and folds is not None:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=folds,
            n_jobs=-1,
            random_state=random_state,
            refit=True,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        metadata = {
            "tuned": True,
            "best_params": search.best_params_,
            "best_cv_score": float(search.best_score_),
        }
        return search.best_estimator_, metadata

    pipeline.fit(x_train, y_train)
    return pipeline, metadata


def _prepare_mlflow(
    log_mlflow: bool,
    tracking_uri: str | None,
    experiment_name: str,
) -> tuple[Any, Any] | tuple[None, None]:
    if not log_mlflow:
        return None, None
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
    except Exception as exc:
        raise RuntimeError("MLflow logging was requested but MLflow could not be imported.") from exc

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return mlflow, infer_signature


def _log_mlflow_run(
    mlflow: Any,
    infer_signature: Any,
    model_name: str,
    fitted_model: Pipeline,
    metrics: dict[str, Any],
    fit_metadata: dict[str, Any],
    feature_cols: list[str],
    x_test: pd.DataFrame,
    validation_strategy: str,
    validation_metadata: dict[str, Any],
) -> dict[str, Any]:
    try:
        with mlflow.start_run(run_name=model_name) as run:
            model_params = fitted_model.named_steps["model"].get_params()
            params = {
                "model": model_name,
                "validation_strategy": validation_strategy,
                "n_features": len(feature_cols),
                "tuned": bool(fit_metadata["tuned"]),
                **{f"model__{key}": _format_param_value(value) for key, value in model_params.items()},
            }
            for key, value in validation_metadata.items():
                params[f"validation__{key}"] = _format_param_value(value)
            mlflow.log_params(params)
            if fit_metadata["best_params"]:
                mlflow.log_params(
                    {f"best__{key}": _format_param_value(value) for key, value in fit_metadata["best_params"].items()}
                )
            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value)
                }
            )
            if not pd.isna(fit_metadata["best_cv_score"]):
                mlflow.log_metric("best_cv_roc_auc", float(fit_metadata["best_cv_score"]))
            mlflow.log_text(json.dumps(feature_cols, indent=2), "feature_columns.json")
            mlflow.log_text(json.dumps(validation_metadata, indent=2, default=str), "validation_metadata.json")

            input_example = x_test.head(min(5, len(x_test)))
            signature = infer_signature(input_example, _positive_class_scores(fitted_model, input_example))
            mlflow.sklearn.log_model(
                fitted_model,
                artifact_path="model",
                signature=signature,
                input_example=input_example.head(min(3, len(input_example))),
                serialization_format="cloudpickle",
            )
            return {"model": model_name, "run_id": run.info.run_id, "artifact_uri": run.info.artifact_uri}
    except Exception as exc:
        raise RuntimeError(f"MLflow logging failed for {model_name}.") from exc


def _split_random(
    customer_features: pd.DataFrame,
    feature_cols: list[str],
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x = customer_features[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = customer_features[TARGET_COLUMN].astype(int)
    stratify = y if y.value_counts().min() >= 2 else None
    return train_test_split(x, y, test_size=0.25, random_state=random_state, stratify=stratify)


def train_model(
    customer_features: pd.DataFrame,
    output_dir: str | Path = "models",
    log_mlflow: bool = True,
    random_state: int = RANDOM_STATE,
    validation_features: pd.DataFrame | None = None,
    validation_strategy: str = "random_customer_split",
    validation_metadata: dict[str, Any] | None = None,
    leakage_safe_features: bool = False,
    tune_hyperparameters: bool = True,
    cv_folds: int = 3,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "insy684-churn",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train candidate models and save the best pipeline artifact."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_metadata = validation_metadata or {}

    feature_cols = get_model_feature_columns(customer_features, leakage_safe=leakage_safe_features)
    if validation_features is None:
        x_train, x_test, y_train, y_test = _split_random(customer_features, feature_cols, random_state)
    else:
        x_train = customer_features[feature_cols].replace([np.inf, -np.inf], np.nan)
        y_train = customer_features[TARGET_COLUMN].astype(int)
        x_test = validation_features.reindex(columns=feature_cols).replace([np.inf, -np.inf], np.nan)
        y_test = validation_features[TARGET_COLUMN].astype(int)

    specs = _candidate_specs(random_state)
    if y_train.nunique() < 2:
        specs = {"dummy_majority": specs["dummy_majority"]}

    mlflow, infer_signature = _prepare_mlflow(log_mlflow, mlflow_tracking_uri, mlflow_experiment_name)
    experiment_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    mlflow_runs: list[dict[str, Any]] = []

    for name, spec in specs.items():
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        fitted_model, fit_metadata = _fit_candidate(
            name=name,
            estimator=spec["estimator"],
            param_distributions=spec["params"],
            n_iter=spec["n_iter"],
            x_train=x_train,
            y_train=y_train,
            tune_hyperparameters=tune_hyperparameters,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        y_pred = fitted_model.predict(x_test)
        y_score = _positive_class_scores(fitted_model, x_test)
        metrics = _classification_metrics(
            y_test=y_test,
            y_pred=y_pred,
            y_score=y_score,
            run_id=f"{started_at}_{name}",
            model_name=name,
            n_train=len(x_train),
            n_features=len(feature_cols),
        )
        metrics.update(
            {
                "positive_rate_train": float(y_train.mean()),
                "validation_strategy": validation_strategy,
                "tuned": bool(fit_metadata["tuned"]),
                "best_cv_roc_auc": fit_metadata["best_cv_score"],
                "best_params": json.dumps(fit_metadata["best_params"], default=_json_default),
            }
        )
        experiment_rows.append(metrics)
        fitted_models[name] = fitted_model

        if mlflow is not None and infer_signature is not None:
            mlflow_runs.append(
                _log_mlflow_run(
                    mlflow=mlflow,
                    infer_signature=infer_signature,
                    model_name=name,
                    fitted_model=fitted_model,
                    metrics=metrics,
                    fit_metadata=fit_metadata,
                    feature_cols=feature_cols,
                    x_test=x_test,
                    validation_strategy=validation_strategy,
                    validation_metadata=validation_metadata,
                )
            )

    experiments = pd.DataFrame(experiment_rows).sort_values(
        ["roc_auc", "average_precision", "f1"], ascending=False, na_position="last"
    )
    best_name = str(experiments.iloc[0]["model"])
    artifact = {
        "model": fitted_models[best_name],
        "feature_columns": feature_cols,
        "target_column": TARGET_COLUMN,
        "best_model_name": best_name,
        "metrics": experiments.iloc[0].to_dict(),
        "threshold": 0.30,
        "validation_strategy": validation_strategy,
        "validation_metadata": validation_metadata,
        "leakage_safe_features": leakage_safe_features,
        "tune_hyperparameters": tune_hyperparameters,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    model_path = output_dir / "churn_model.joblib"
    joblib.dump(artifact, model_path)

    reports_dir = output_dir.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    experiments.to_csv(reports_dir / "experiment_log.csv", index=False)
    (reports_dir / "best_model_metrics.json").write_text(json.dumps(artifact["metrics"], indent=2, default=str))
    (reports_dir / "feature_columns.json").write_text(json.dumps(feature_cols, indent=2))
    (reports_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "validation_strategy": validation_strategy,
                "validation_metadata": validation_metadata,
                "leakage_safe_features": leakage_safe_features,
                "tune_hyperparameters": tune_hyperparameters,
                "model_path": str(model_path),
                "created_at": artifact["created_at"],
            },
            indent=2,
            default=str,
        )
    )
    if mlflow_runs:
        (reports_dir / "mlflow_run_summary.json").write_text(json.dumps(mlflow_runs, indent=2, default=str))

    return artifact, experiments


def infer_time_cutoffs(
    orders: pd.DataFrame,
    label_horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Infer train and validation cutoffs from the available order date range."""
    order_dates = pd.to_datetime(orders["order_date"], errors="coerce").dropna()
    if order_dates.empty:
        raise ValueError("Cannot infer time cutoffs because orders.order_date has no valid dates.")

    max_date = order_dates.max().normalize()
    min_date = order_dates.min().normalize()
    horizon = pd.Timedelta(days=label_horizon_days)
    test_cutoff = max_date - horizon
    train_cutoff = test_cutoff - horizon
    if train_cutoff <= min_date:
        available_days = max((test_cutoff - min_date).days, 1)
        train_cutoff = min_date + pd.Timedelta(days=max(1, available_days // 2))
    if train_cutoff >= test_cutoff:
        raise ValueError("Not enough date range to create separate train and validation cutoffs.")
    return train_cutoff, test_cutoff


def train_time_safe_model(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    output_dir: str | Path = "models",
    train_cutoff_date: str | pd.Timestamp | None = None,
    test_cutoff_date: str | pd.Timestamp | None = None,
    label_horizon_days: int = DEFAULT_HORIZON_DAYS,
    log_mlflow: bool = True,
    random_state: int = RANDOM_STATE,
    tune_hyperparameters: bool = True,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "insy684-churn",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train on an earlier feature snapshot and validate on a later snapshot."""
    if train_cutoff_date is None or test_cutoff_date is None:
        inferred_train_cutoff, inferred_test_cutoff = infer_time_cutoffs(orders, label_horizon_days)
        train_cutoff_date = train_cutoff_date or inferred_train_cutoff
        test_cutoff_date = test_cutoff_date or inferred_test_cutoff

    train_cutoff = pd.to_datetime(train_cutoff_date)
    test_cutoff = pd.to_datetime(test_cutoff_date)
    if train_cutoff >= test_cutoff:
        raise ValueError("train_cutoff_date must be earlier than test_cutoff_date.")

    train_features = build_customer_features(
        orders,
        customers,
        add_segments=True,
        random_state=random_state,
        feature_cutoff_date=train_cutoff,
        label_horizon_days=label_horizon_days,
    )
    test_features = build_customer_features(
        orders,
        customers,
        add_segments=True,
        random_state=random_state,
        feature_cutoff_date=test_cutoff,
        label_horizon_days=label_horizon_days,
    )
    metadata = {
        "train_cutoff_date": _date_iso(train_cutoff),
        "test_cutoff_date": _date_iso(test_cutoff),
        "label_horizon_days": int(label_horizon_days),
        "train_label_window_end": _date_iso(train_cutoff + pd.Timedelta(days=label_horizon_days)),
        "test_label_window_end": _date_iso(test_cutoff + pd.Timedelta(days=label_horizon_days)),
    }
    return train_model(
        train_features,
        output_dir=output_dir,
        log_mlflow=log_mlflow,
        random_state=random_state,
        validation_features=test_features,
        validation_strategy="rolling_time_cutoff",
        validation_metadata=metadata,
        leakage_safe_features=True,
        tune_hyperparameters=tune_hyperparameters,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment_name=mlflow_experiment_name,
    )


def train_from_data_dir(
    data_dir: str | Path | None = None,
    output_dir: str | Path = "models",
    validation_strategy: str = "time",
    label_horizon_days: int = DEFAULT_HORIZON_DAYS,
    train_cutoff_date: str | None = None,
    test_cutoff_date: str | None = None,
    log_mlflow: bool = True,
    tune_hyperparameters: bool = True,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "insy684-churn",
) -> tuple[dict[str, Any], pd.DataFrame]:
    tables = load_project_tables(data_dir)
    if validation_strategy == "time":
        return train_time_safe_model(
            tables["orders"],
            tables["customers"],
            output_dir=output_dir,
            train_cutoff_date=train_cutoff_date,
            test_cutoff_date=test_cutoff_date,
            label_horizon_days=label_horizon_days,
            log_mlflow=log_mlflow,
            tune_hyperparameters=tune_hyperparameters,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_experiment_name=mlflow_experiment_name,
        )

    customer_features = build_customer_features(tables["orders"], tables["customers"], add_segments=True)
    return train_model(
        customer_features,
        output_dir=output_dir,
        log_mlflow=log_mlflow,
        validation_strategy="random_customer_split",
        validation_metadata={"note": "Legacy random split over customer snapshots."},
        tune_hyperparameters=tune_hyperparameters,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment_name=mlflow_experiment_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the INSY684 churn model.")
    parser.add_argument("--data-dir", default=None, help="Dataset folder. Defaults to DATA_DIR or kagglehub.")
    parser.add_argument("--output-dir", default="models", help="Directory for the saved model artifact.")
    parser.add_argument(
        "--validation-strategy",
        choices=["time", "random"],
        default="time",
        help="Use rolling cutoff validation or the legacy random customer split.",
    )
    parser.add_argument("--label-horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--train-cutoff-date", default=None, help="Feature cutoff for the training snapshot.")
    parser.add_argument("--test-cutoff-date", default=None, help="Feature cutoff for the validation snapshot.")
    parser.add_argument("--no-tuning", action="store_true", help="Disable RandomizedSearchCV tuning.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    parser.add_argument("--mlflow-tracking-uri", default=None, help="Optional MLflow tracking URI.")
    parser.add_argument("--mlflow-experiment-name", default="insy684-churn")
    args = parser.parse_args()

    artifact, experiments = train_from_data_dir(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        validation_strategy=args.validation_strategy,
        label_horizon_days=args.label_horizon_days,
        train_cutoff_date=args.train_cutoff_date,
        test_cutoff_date=args.test_cutoff_date,
        log_mlflow=not args.no_mlflow,
        tune_hyperparameters=not args.no_tuning,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        mlflow_experiment_name=args.mlflow_experiment_name,
    )
    print(experiments.round(4).to_string(index=False))
    print(f"Best model: {artifact['best_model_name']}")
    print(f"Validation strategy: {artifact['validation_strategy']}")
    print(f"Saved model: {Path(args.output_dir) / 'churn_model.joblib'}")


if __name__ == "__main__":
    main()
