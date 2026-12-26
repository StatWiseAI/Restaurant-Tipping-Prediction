# ============================================================
# engine.py — validation, segmentation & tipping model
# ============================================================
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

TARGET = "tip_amount"
NUMERIC = ["total_bill", "num_items", "party_size", "wait_time_minutes",
           "service_rating", "server_experience_years"]
CATEGORICAL = ["meal_type", "day_of_week", "time_of_day", "customer_type",
               "age_group", "payment_method", "special_occasion", "weather"]
REQUIRED = NUMERIC + [TARGET]


class DataError(ValueError):
    pass


def read_any(file_obj, name):
    if str(name).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    return pd.read_csv(file_obj)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    ren = {c: re.sub(r"[\s]+", "_", str(c)).strip().lower() for c in df.columns}
    df = df.rename(columns=ren)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): <b>{', '.join(missing)}</b>. "
                        "See the Data Structure tab, or download the template.")
    for c in REQUIRED:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[NUMERIC + [TARGET]].dropna().empty or df[NUMERIC + [TARGET]].notna().sum().sum() < 50:
        raise DataError("The numeric columns contain too few readable values to analyse.")
    df = df.dropna(subset=[TARGET, "total_bill"])
    for c in CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].astype("string").str.strip()
    df = df[df["tip_amount"] >= 0]
    if len(df) < 50:
        raise DataError(f"At least ~50 valid rows are needed (found {len(df)}).")
    return df.reset_index(drop=True)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "tip_percentage" not in df.columns:
        df["tip_percentage"] = df[TARGET] / df["total_bill"] * 100
    df.loc[df["tip_percentage"] > 100, "tip_percentage"] = np.nan  # implausible
    return df


def model_frame(df: pd.DataFrame):
    cols = NUMERIC + [c for c in CATEGORICAL if c in df.columns]
    X = pd.get_dummies(df[cols].copy(), columns=[c for c in CATEGORICAL if c in df.columns],
                       drop_first=True, dtype=float)
    X = X.fillna(X.median(numeric_only=True))
    y = df[TARGET]
    return X, y


def train(df: pd.DataFrame):
    X, y = model_frame(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)
    return {
        "model": rf, "r2": r2_score(yte, pred), "mae": mean_absolute_error(yte, pred),
        "rmse": float(np.sqrt(((yte - pred) ** 2).mean())),
        "actual": yte, "predicted": pred,
        "importance": pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False),
        "n_train": len(Xtr), "n_test": len(Xte),
    }


def template_csv() -> bytes:
    n = 6
    tpl = pd.DataFrame({
        "total_bill": [60.75, 165.93, 88.40, 42.10, 120.00, 75.30],
        "num_items": [2, 4, 3, 2, 5, 3],
        "meal_type": ["Lunch", "Dinner"] * 3,
        "day_of_week": ["Wednesday", "Tuesday", "Friday", "Saturday", "Sunday", "Monday"],
        "time_of_day": ["Morning", "Evening", "Evening", "Evening", "Lunch", "Morning"],
        "party_size": [1, 4, 2, 3, 6, 2],
        "customer_type": ["Tourist", "Regular", "Regular", "Tourist", "Regular", "Tourist"],
        "age_group": ["46-60", "26-45"] * 3,
        "wait_time_minutes": [8, 15, 12, 20, 9, 11],
        "service_rating": [5, 4, 4.5, 3.5, 5, 4],
        "server_experience_years": [6.4, 9.1, 3.2, 1.8, 12.0, 5.5],
        "tip_amount": [11.14, 46.49, 17.20, 6.10, 29.90, 13.60],
    })
    return tpl.to_csv(index=False).encode()
