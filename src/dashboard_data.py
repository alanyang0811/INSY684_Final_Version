"""CSV-backed data helpers for the FastAPI dashboard."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DashboardDataset:
    name: str
    records: list[dict[str, Any]]
    columns: list[str]
    path: str | None = None
    warning: str | None = None

    @property
    def has_records(self) -> bool:
        return bool(self.records)


CSV_SOURCES: dict[str, list[str]] = {
    "performance": ["rfm_experiment_log.csv", "docs/rfm_experiment_log.csv", "reports/experiment_log.csv"],
    "feature_importance": ["rfm_feature_importance_part6.csv", "docs/rfm_feature_importance_part6.csv"],
    "action_matrix": ["rfm_action_matrix_part6.csv", "docs/rfm_action_matrix_part6.csv"],
    "fairness": ["rfm_fairness_slice_part7.csv", "docs/rfm_fairness_slice_part7.csv"],
    "drift": ["rfm_drift_report_part9.csv", "docs/rfm_drift_report_part9.csv"],
    "monitoring_summary": ["rfm_monitoring_summary_part9.csv", "docs/rfm_monitoring_summary_part9.csv"],
    "segment_summary": [
        "rfm_segment_summary.csv",
        "rfm_customer_segment_summary.csv",
        "docs/rfm_segment_summary.csv",
        "docs/rfm_customer_segment_summary.csv",
    ],
    "segmentation_comparison": ["rfm_segmentation_comparison.csv", "docs/rfm_segmentation_comparison.csv"],
}


def _display_label(value: str) -> str:
    return value.replace("_", " ").replace("-", " ").title()


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{key: _clean_value(value) for key, value in row.items()} for row in df.to_dict(orient="records")]


def _existing_path(paths: list[str], base_dir: Path) -> Path | None:
    for relative_path in paths:
        path = base_dir / relative_path
        if path.exists():
            return path
    return None


def load_dashboard_csv(
    source_key: str,
    *,
    base_dir: Path = PROJECT_ROOT,
    limit: int | None = None,
    sort_by: str | None = None,
    ascending: bool = False,
) -> DashboardDataset:
    """Load a generated dashboard CSV and return an empty dataset if it is missing."""

    paths = CSV_SOURCES[source_key]
    path = _existing_path(paths, base_dir)
    name = _display_label(source_key)
    if path is None:
        return DashboardDataset(
            name=name,
            records=[],
            columns=[],
            warning=f"{name} CSV is not available yet. Re-run the notebook/script that generates this summary.",
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return DashboardDataset(name=name, records=[], columns=[], warning=f"Could not load {path.name}: {exc}")

    if sort_by and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending, na_position="last")
    if limit is not None:
        df = df.head(limit)

    return DashboardDataset(
        name=name,
        records=_clean_records(df),
        columns=list(df.columns),
        path=str(path.relative_to(base_dir)),
    )


def records_for_api(dataset: DashboardDataset) -> list[dict[str, Any]]:
    return dataset.records


def load_performance(*, base_dir: Path = PROJECT_ROOT) -> DashboardDataset:
    return load_dashboard_csv("performance", base_dir=base_dir, sort_by="roc_auc")


def load_feature_importance(*, base_dir: Path = PROJECT_ROOT, limit: int = 12) -> DashboardDataset:
    return load_dashboard_csv("feature_importance", base_dir=base_dir, limit=limit, sort_by="importance")


def load_action_matrix(*, base_dir: Path = PROJECT_ROOT) -> DashboardDataset:
    return load_dashboard_csv("action_matrix", base_dir=base_dir)


def load_fairness(*, base_dir: Path = PROJECT_ROOT) -> DashboardDataset:
    return load_dashboard_csv("fairness", base_dir=base_dir)


def load_drift(*, base_dir: Path = PROJECT_ROOT) -> DashboardDataset:
    return load_dashboard_csv("drift", base_dir=base_dir, sort_by="psi")


def load_monitoring_summary(*, base_dir: Path = PROJECT_ROOT) -> DashboardDataset:
    return load_dashboard_csv("monitoring_summary", base_dir=base_dir)


def load_segment_summary(*, base_dir: Path = PROJECT_ROOT) -> DashboardDataset:
    return load_dashboard_csv("segment_summary", base_dir=base_dir)


def load_segmentation_comparison(*, base_dir: Path = PROJECT_ROOT, limit: int = 8) -> DashboardDataset:
    return load_dashboard_csv("segmentation_comparison", base_dir=base_dir, limit=limit, sort_by="metric_rank", ascending=True)


def load_dashboard_context(*, base_dir: Path = PROJECT_ROOT) -> dict[str, Any]:
    performance = load_performance(base_dir=base_dir)
    feature_importance = load_feature_importance(base_dir=base_dir)
    action_matrix = load_action_matrix(base_dir=base_dir)
    fairness = load_fairness(base_dir=base_dir)
    drift = load_drift(base_dir=base_dir)
    monitoring_summary = load_monitoring_summary(base_dir=base_dir)
    segment_summary = load_segment_summary(base_dir=base_dir)
    segmentation_comparison = load_segmentation_comparison(base_dir=base_dir)

    fairness_attributes = sorted(
        {str(record["attribute"]) for record in fairness.records if record.get("attribute") is not None}
    )

    metric_cards = _build_metric_cards(performance, feature_importance, drift, monitoring_summary)

    return {
        "metric_cards": metric_cards,
        "performance": performance,
        "feature_importance": feature_importance,
        "action_matrix": action_matrix,
        "fairness": fairness,
        "fairness_attributes": fairness_attributes,
        "drift": drift,
        "monitoring_summary": monitoring_summary,
        "segment_summary": segment_summary,
        "segmentation_comparison": segmentation_comparison,
    }


def _build_metric_cards(
    performance: DashboardDataset,
    feature_importance: DashboardDataset,
    drift: DashboardDataset,
    monitoring_summary: DashboardDataset,
) -> list[dict[str, str]]:
    best_model = performance.records[0] if performance.records else {}
    top_feature = feature_importance.records[0] if feature_importance.records else {}
    high_drift_count = sum(1 for record in drift.records if str(record.get("severity", "")).lower() == "high")
    review_count = sum(1 for record in monitoring_summary.records if str(record.get("status", "")).lower() == "review")

    return [
        {
            "label": "Best ROC-AUC",
            "value": _format_number(best_model.get("roc_auc")),
            "note": str(best_model.get("model", "Awaiting run")).replace("_", " "),
        },
        {
            "label": "Best PR-AUC",
            "value": _format_number(best_model.get("pr_auc") or best_model.get("average_precision")),
            "note": "Useful for imbalanced churn",
        },
        {
            "label": "Top Driver",
            "value": str(top_feature.get("feature", "Not available")).replace("_", " "),
            "note": f"Importance {_format_number(top_feature.get('importance'))}",
        },
        {
            "label": "Monitoring Flags",
            "value": str(high_drift_count + review_count),
            "note": f"{high_drift_count} high drift, {review_count} review items",
        },
    ]


def _format_number(value: Any) -> str:
    cleaned = _clean_value(value)
    if cleaned is None:
        return "N/A"
    if isinstance(cleaned, int):
        return f"{cleaned:,}"
    if isinstance(cleaned, float):
        return f"{cleaned:.3f}"
    return str(cleaned)
