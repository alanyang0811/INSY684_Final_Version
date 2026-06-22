"""Data loading and validation helpers for the churn project."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

DATASET_SLUG = "meruvakodandasuraj/e-commerce-customer-behavior-and-sales-20202026"

ORDER_REQUIRED_COLUMNS = {
    "customer_id",
    "order_id",
    "order_date",
    "total_amount_usd",
    "quantity",
}

CUSTOMER_REQUIRED_COLUMNS = {
    "customer_id",
    "registration_date",
    "days_since_last_purchase",
    "churned",
}


def clean_column(name: str) -> str:
    """Normalize raw dataset column names for reliable downstream matching."""
    name = str(name).strip().lower()
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "unnamed_column"


def find_tabular_files(root: str | Path) -> list[Path]:
    """Find supported tabular files below a data directory."""
    root = Path(root)
    files: list[Path] = []
    for pattern in ("*.csv", "*.xlsx", "*.xls", "*.parquet", "*.json"):
        files.extend(root.rglob(pattern))
    return sorted(files, key=lambda path: path.stat().st_size, reverse=True)


def load_table(path: str | Path) -> pd.DataFrame:
    """Load a supported tabular file and clean its column names."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")

    df.columns = [clean_column(col) for col in df.columns]
    return df


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve DATA_DIR or download the Kaggle dataset with kagglehub if available."""
    if data_dir is None:
        data_dir = os.environ.get("DATA_DIR")

    if data_dir:
        return Path(data_dir)

    try:
        import kagglehub

        return Path(kagglehub.dataset_download(DATASET_SLUG))
    except Exception as exc:
        cached = (
            Path.home()
            / ".cache"
            / "kagglehub"
            / "datasets"
            / "meruvakodandasuraj"
            / "e-commerce-customer-behavior-and-sales-20202026"
            / "versions"
            / "1"
        )
        if cached.exists():
            return cached
        raise RuntimeError(
            "Dataset is not local and KaggleHub download failed. "
            "Set DATA_DIR to the downloaded dataset folder."
        ) from exc


def _pick_file(files: list[Path], token: str, fallback_index: int) -> Path:
    matches = [path for path in files if token in path.stem.lower()]
    if matches:
        return matches[0]
    try:
        return files[fallback_index]
    except IndexError as exc:
        raise FileNotFoundError(f"Could not find a {token!r} data file.") from exc


def load_project_tables(data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load orders, customers, product summary, and monthly revenue tables."""
    data_root = resolve_data_dir(data_dir)
    files = find_tabular_files(data_root)
    if len(files) < 2:
        raise FileNotFoundError(f"Expected at least orders.csv and customers.csv under {data_root}.")

    paths = {
        "orders": _pick_file(files, "orders", 0),
        "customers": _pick_file(files, "customers", 1),
    }
    optional_tokens = {
        "product_summary": "product",
        "monthly_revenue": "monthly",
    }
    for key, token in optional_tokens.items():
        matches = [path for path in files if token in path.stem.lower()]
        if matches:
            paths[key] = matches[0]

    tables = {name: load_table(path) for name, path in paths.items()}

    for col in ("order_date", "delivery_date"):
        if col in tables["orders"].columns:
            tables["orders"][col] = pd.to_datetime(tables["orders"][col], errors="coerce")
    if "registration_date" in tables["customers"].columns:
        tables["customers"]["registration_date"] = pd.to_datetime(
            tables["customers"]["registration_date"], errors="coerce"
        )

    return tables


def validate_required_columns(orders: pd.DataFrame, customers: pd.DataFrame) -> None:
    """Raise a clear error when the two modeling tables are missing required fields."""
    missing_orders = sorted(ORDER_REQUIRED_COLUMNS - set(orders.columns))
    missing_customers = sorted(CUSTOMER_REQUIRED_COLUMNS - set(customers.columns))
    if missing_orders or missing_customers:
        messages = []
        if missing_orders:
            messages.append(f"orders missing: {missing_orders}")
        if missing_customers:
            messages.append(f"customers missing: {missing_customers}")
        raise ValueError("; ".join(messages))

