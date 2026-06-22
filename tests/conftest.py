from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_orders() -> pd.DataFrame:
    rows = []
    for customer_id in range(1, 13):
        for order_num in range(1, 3):
            rows.append(
                {
                    "customer_id": customer_id,
                    "order_id": f"O{customer_id:03d}-{order_num}",
                    "order_date": f"2026-01-{min(customer_id + order_num, 28):02d}",
                    "total_amount_usd": 40 + customer_id * 8 + order_num,
                    "quantity": order_num,
                    "returned": int(customer_id % 5 == 0),
                    "session_duration_minutes": 5 + customer_id,
                    "pages_viewed_before_purchase": 2 + order_num,
                    "discount_pct": 0.05 * (customer_id % 3),
                    "delivery_days": 3 + order_num,
                    "customer_rating": 4.0,
                    "category": "Electronics" if customer_id % 2 else "Home",
                    "product_name": f"Product {order_num}",
                    "device_used": "Mobile" if customer_id % 2 else "Desktop",
                    "payment_method": "Credit Card",
                    "is_repeat_customer": 1,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def sample_customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": list(range(1, 13)),
            "registration_date": [f"2025-{((i - 1) % 12) + 1:02d}-01" for i in range(1, 13)],
            "age": [22, 28, 31, 35, 42, 45, 52, 56, 29, 33, 39, 48],
            "gender": ["Female", "Male"] * 6,
            "country": ["Canada", "United States", "Brazil"] * 4,
            "membership_tier": ["Bronze", "Silver", "Gold"] * 4,
            "total_orders": [2, 4, 5, 3, 7, 8, 4, 6, 2, 5, 9, 3],
            "total_spend_usd": [120, 350, 460, 220, 800, 900, 300, 760, 140, 520, 1000, 260],
            "avg_order_value_usd": [60, 88, 92, 73, 114, 112, 75, 127, 70, 104, 111, 87],
            "days_since_last_purchase": [12, 40, 65, 15, 120, 90, 35, 80, 20, 55, 110, 30],
            "preferred_category": ["Electronics", "Home", "Fashion"] * 4,
            "preferred_device": ["Mobile", "Desktop"] * 6,
            "preferred_payment_method": ["Credit Card"] * 12,
            "returns_made": [0, 1, 0, 0, 2, 1, 0, 1, 0, 0, 2, 0],
            "wishlist_items": [1, 2, 3, 1, 5, 4, 2, 3, 1, 2, 5, 1],
            "reviews_given": [0, 1, 2, 1, 3, 4, 1, 2, 0, 2, 3, 1],
            "avg_review_score": [4.1, 4.0, 3.8, 4.5, 3.2, 3.5, 4.2, 3.9, 4.6, 4.1, 3.3, 4.0],
            "churned": [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0],
        }
    )
