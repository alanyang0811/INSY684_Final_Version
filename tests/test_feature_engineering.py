from src.feature_engineering import build_customer_features, get_model_feature_columns


def test_feature_engineering_output_shape(sample_orders, sample_customers):
    features = build_customer_features(sample_orders, sample_customers, add_segments=True)

    assert features.shape[0] == sample_customers.shape[0]
    assert "observed_orders" in features.columns
    assert "observed_recency_days" in features.columns
    assert "segment_label" in features.columns


def test_cutoff_features_use_only_pre_cutoff_orders(sample_orders, sample_customers):
    features = build_customer_features(
        sample_orders,
        sample_customers,
        add_segments=False,
        feature_cutoff_date="2026-01-08",
        label_horizon_days=5,
    )

    customer_one = features.loc[features["customer_id"] == 1].iloc[0]
    customer_ten = features.loc[features["customer_id"] == 10].iloc[0]

    assert customer_one["observed_orders"] == 2
    assert customer_one["future_orders_in_horizon"] == 0
    assert customer_one["churned"] == 1
    assert customer_ten["observed_orders"] == 0
    assert customer_ten["future_orders_in_horizon"] == 2
    assert customer_ten["churned"] == 0


def test_leakage_safe_feature_columns_drop_full_history_snapshot_fields(sample_orders, sample_customers):
    features = build_customer_features(
        sample_orders,
        sample_customers,
        add_segments=True,
        feature_cutoff_date="2026-01-08",
        label_horizon_days=5,
    )

    feature_columns = get_model_feature_columns(features, leakage_safe=True)

    assert "observed_orders" in feature_columns
    assert "registration_age_days" in feature_columns
    assert "total_orders" not in feature_columns
    assert "days_since_last_purchase" not in feature_columns
    assert "segment_label" not in feature_columns
    assert "future_orders_in_horizon" not in feature_columns
