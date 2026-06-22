import pytest

from src.data_preprocessing import validate_required_columns


def test_required_columns_present(sample_orders, sample_customers):
    validate_required_columns(sample_orders, sample_customers)


def test_required_columns_error_when_missing(sample_orders, sample_customers):
    orders = sample_orders.drop(columns=["order_id"])
    with pytest.raises(ValueError, match="orders missing"):
        validate_required_columns(orders, sample_customers)
