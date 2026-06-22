"""Notebook-aligned customer feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_preprocessing import validate_required_columns

RANDOM_STATE = 42
TARGET_COLUMN = "churned"
TIME_VARIANT_CUSTOMER_COLUMNS = {
    "total_orders",
    "total_spend_usd",
    "avg_order_value_usd",
    "days_since_last_purchase",
    "preferred_category",
    "preferred_device",
    "preferred_payment_method",
    "membership_tier",
    "returns_made",
    "wishlist_items",
    "reviews_given",
    "avg_review_score",
}
LABEL_METADATA_COLUMNS = {
    "future_orders_in_horizon",
    "label_window_start",
    "label_window_end",
    "label_horizon_days",
}


def mode_or_missing(series: pd.Series):
    values = series.dropna()
    if values.empty:
        return np.nan
    return values.mode().iloc[0]


def build_customer_features(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    add_segments: bool = True,
    random_state: int = RANDOM_STATE,
    feature_cutoff_date: str | pd.Timestamp | None = None,
    label_horizon_days: int | None = None,
) -> pd.DataFrame:
    """Aggregate orders to customer grain and join to customer profile data.

    When ``feature_cutoff_date`` is provided, only orders on or before that
    date are used for model features. If ``label_horizon_days`` is also
    provided, the target is rebuilt as a forward-looking inactivity label:
    customers with no orders after the cutoff through the horizon end are
    marked as churned.
    """
    orders = orders.copy()
    all_orders = orders.copy()
    customers = customers.copy()
    validate_required_columns(orders, customers)

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    all_orders["order_date"] = pd.to_datetime(all_orders["order_date"], errors="coerce")
    if "registration_date" in customers.columns:
        customers["registration_date"] = pd.to_datetime(customers["registration_date"], errors="coerce")

    cutoff_date = pd.to_datetime(feature_cutoff_date) if feature_cutoff_date is not None else None
    if cutoff_date is not None:
        orders = orders[orders["order_date"].le(cutoff_date)].copy()
        reference_date = cutoff_date + pd.Timedelta(days=1)
    else:
        reference_date = orders["order_date"].max() + pd.Timedelta(days=1)

    aggregations = {
        "observed_orders": ("order_id", "nunique"),
        "observed_revenue": ("total_amount_usd", "sum"),
        "observed_avg_order_value": ("total_amount_usd", "mean"),
        "first_order_date": ("order_date", "min"),
        "last_order_date": ("order_date", "max"),
        "observed_quantity": ("quantity", "sum"),
    }
    optional_aggs = {
        "order_return_rate": ("returned", "mean"),
        "orders_returned": ("returned", "sum"),
        "avg_session_minutes": ("session_duration_minutes", "mean"),
        "total_session_minutes": ("session_duration_minutes", "sum"),
        "avg_pages_before_purchase": ("pages_viewed_before_purchase", "mean"),
        "avg_discount_pct": ("discount_pct", "mean"),
        "avg_delivery_days": ("delivery_days", "mean"),
        "avg_customer_rating": ("customer_rating", "mean"),
        "category_diversity": ("category", "nunique"),
        "product_diversity": ("product_name", "nunique"),
        "dominant_category": ("category", mode_or_missing),
        "dominant_device": ("device_used", mode_or_missing),
        "dominant_payment_method": ("payment_method", mode_or_missing),
        "repeat_order_share": ("is_repeat_customer", "mean"),
    }
    for output_col, (input_col, func) in optional_aggs.items():
        if input_col in orders.columns:
            aggregations[output_col] = (input_col, func)

    order_features = orders.groupby("customer_id").agg(**aggregations).reset_index()
    order_features["observed_recency_days"] = (reference_date - order_features["last_order_date"]).dt.days
    order_features["observed_tenure_days"] = (
        order_features["last_order_date"] - order_features["first_order_date"]
    ).dt.days.clip(lower=0)

    customer_features = customers.merge(order_features, on="customer_id", how="left", validate="one_to_one")
    if cutoff_date is not None and "registration_date" in customer_features.columns:
        known_at_cutoff = customer_features["registration_date"].isna() | customer_features["registration_date"].le(
            cutoff_date
        )
        customer_features = customer_features.loc[known_at_cutoff].copy()

    customer_features["has_observed_orders"] = customer_features["observed_orders"].notna().astype(int)

    numeric_fill_zero = [
        "observed_orders",
        "observed_revenue",
        "observed_avg_order_value",
        "observed_quantity",
        "order_return_rate",
        "orders_returned",
        "avg_session_minutes",
        "total_session_minutes",
        "avg_pages_before_purchase",
        "avg_discount_pct",
        "avg_delivery_days",
        "avg_customer_rating",
        "category_diversity",
        "product_diversity",
        "repeat_order_share",
        "observed_tenure_days",
    ]
    for col in numeric_fill_zero:
        if col in customer_features.columns:
            customer_features[col] = customer_features[col].fillna(0)

    if cutoff_date is None:
        recency_fallback = customer_features["days_since_last_purchase"]
    else:
        recency_fallback = (reference_date - customer_features["registration_date"]).dt.days.clip(lower=0)
    customer_features["observed_recency_days"] = customer_features["observed_recency_days"].fillna(recency_fallback)
    for col in ("dominant_category", "dominant_device", "dominant_payment_method"):
        if col in customer_features.columns:
            customer_features[col] = customer_features[col].fillna("No observed orders")

    customer_features["registration_age_days"] = (
        reference_date - customer_features["registration_date"]
    ).dt.days.clip(lower=0)

    if cutoff_date is not None and label_horizon_days is not None:
        label_window_end = cutoff_date + pd.Timedelta(days=label_horizon_days)
        future_orders = all_orders[
            all_orders["order_date"].gt(cutoff_date) & all_orders["order_date"].le(label_window_end)
        ]
        future_counts = (
            future_orders.groupby("customer_id")["order_id"]
            .nunique()
            .rename("future_orders_in_horizon")
            .reset_index()
        )
        customer_features = customer_features.merge(future_counts, on="customer_id", how="left")
        customer_features["future_orders_in_horizon"] = (
            customer_features["future_orders_in_horizon"].fillna(0).astype(int)
        )
        customer_features[TARGET_COLUMN] = (customer_features["future_orders_in_horizon"] == 0).astype(int)
        customer_features["label_window_start"] = cutoff_date + pd.Timedelta(days=1)
        customer_features["label_window_end"] = label_window_end
        customer_features["label_horizon_days"] = int(label_horizon_days)

    if add_segments:
        customer_features = add_customer_segments(customer_features, random_state=random_state)

    return customer_features


def add_customer_segments(customer_features: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Add the three notebook-style RFM customer segments when enough rows exist."""
    customer_features = customer_features.copy()
    segment_numeric_features = [
        "days_since_last_purchase",
        "total_orders",
        "total_spend_usd",
        "avg_order_value_usd",
        "returns_made",
        "wishlist_items",
        "reviews_given",
        "avg_review_score",
        "observed_orders",
        "observed_revenue",
        "observed_avg_order_value",
        "order_return_rate",
        "avg_session_minutes",
        "avg_pages_before_purchase",
        "category_diversity",
        "product_diversity",
        "observed_tenure_days",
    ]
    segment_numeric_features = [col for col in segment_numeric_features if col in customer_features.columns]
    if len(customer_features) < 3 or not segment_numeric_features:
        customer_features["segment_id"] = 0
        customer_features["segment_label"] = "Unsegmented"
        return customer_features

    segment_input = customer_features[segment_numeric_features].replace([np.inf, -np.inf], np.nan)
    segment_preprocess = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    x_segment = segment_preprocess.fit_transform(segment_input)
    n_clusters = min(3, len(customer_features))
    labels = KMeans(n_clusters=n_clusters, n_init=30, random_state=random_state).fit_predict(x_segment)
    customer_features["segment_id"] = labels

    spend_col = "total_spend_usd" if "total_spend_usd" in customer_features.columns else "observed_revenue"
    profile = customer_features.groupby("segment_id").agg(
        churn_rate=(TARGET_COLUMN, "mean"),
        avg_spend=(spend_col, "mean"),
    )
    max_churn_segment = profile["churn_rate"].idxmax()
    max_value_segment = profile["avg_spend"].idxmax()
    labels_by_id = {}
    for segment_id in profile.index:
        if segment_id == max_value_segment:
            labels_by_id[segment_id] = "High-value loyal customers"
        elif segment_id == max_churn_segment:
            labels_by_id[segment_id] = "At-risk regular buyers"
        else:
            labels_by_id[segment_id] = "Low-engagement value seekers"
    customer_features["segment_label"] = customer_features["segment_id"].map(labels_by_id)
    return customer_features


def get_model_feature_columns(customer_features: pd.DataFrame, leakage_safe: bool = False) -> list[str]:
    """Return model features while excluding identifiers, raw timestamps, and target leakage."""
    exclude = {
        "customer_id",
        "registration_date",
        "first_order_date",
        "last_order_date",
        "next_order_date",
        "segment_id",
        "segment_label",
        TARGET_COLUMN,
    }
    exclude.update(LABEL_METADATA_COLUMNS)
    if leakage_safe:
        exclude.update(TIME_VARIANT_CUSTOMER_COLUMNS)
    return [col for col in customer_features.columns if col not in exclude]
