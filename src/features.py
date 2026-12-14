"""Causal, leakage-free feature engineering for ML-05 demand forecasting (T3, T4)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


CATEGORICAL_COLS: List[str] = ["item_id", "meal_slot", "price_band", "day_type", "weather"]
NUMERIC_COLS: List[str] = [
    "day_of_week_num",
    "is_weekend",
    "event_flag",
    "exam_flag",
    "temp_c",
    "unit_cost",
    "selling_price",
    "lag_1_uncensored",
    "lag_7_uncensored",
    "rolling_7_mean_uncensored",
    "rolling_7_std_uncensored",
    "rolling_14_mean_uncensored",
    "rolling_7_mean_obs_sold",
    "rolling_7_censor_rate",
]
FEATURE_COLS: List[str] = CATEGORICAL_COLS + NUMERIC_COLS


def build_feature_table(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal features for open service days (closure days excluded from lag chain)."""
    df = cleaned_df.copy()
    df["service_date_dt"] = pd.to_datetime(df["service_date"])
    df = df.sort_values(["item_id", "service_date_dt", "meal_slot"]).reset_index(drop=True)

    # Filter open days for causal lag chain so closure-day zeros do not corrupt next-day lags
    open_df = df[~df["is_closure_day"]].copy().reset_index(drop=True)
    open_df["day_of_week_num"] = open_df["service_date_dt"].dt.weekday
    open_df["is_weekend"] = (open_df["day_of_week_num"] >= 5).astype(int)

    grp = open_df.groupby("item_id", group_keys=False)

    open_df["lag_1_uncensored"] = grp["unconstrained_demand_est"].shift(1)
    open_df["lag_7_uncensored"] = grp["unconstrained_demand_est"].shift(7)
    open_df["rolling_7_mean_uncensored"] = grp["unconstrained_demand_est"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    open_df["rolling_7_std_uncensored"] = grp["unconstrained_demand_est"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=2).std()
    )
    open_df["rolling_14_mean_uncensored"] = grp["unconstrained_demand_est"].transform(
        lambda s: s.shift(1).rolling(14, min_periods=1).mean()
    )
    open_df["rolling_7_mean_obs_sold"] = grp["units_sold"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    open_df["rolling_7_censor_rate"] = grp["is_censored"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )

    # Fill cold-start first-day NaNs using causal expanding/item-level fallback or first observed baseline
    item_first = open_df.groupby("item_id")["unconstrained_demand_est"].transform("first")
    for col in (
        "lag_1_uncensored",
        "lag_7_uncensored",
        "rolling_7_mean_uncensored",
        "rolling_14_mean_uncensored",
        "rolling_7_mean_obs_sold",
    ):
        open_df[col] = open_df[col].fillna(open_df["rolling_7_mean_uncensored"]).fillna(item_first)

    open_df["rolling_7_std_uncensored"] = open_df["rolling_7_std_uncensored"].fillna(6.0)
    open_df["rolling_7_censor_rate"] = open_df["rolling_7_censor_rate"].fillna(0.0)

    # Same-regime (weekday vs weekend) seasonal rolling baseline feature
    open_df["regime_rolling_14_obs"] = (
        open_df.groupby(["item_id", "is_weekend"])["units_sold"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
        .fillna(open_df["rolling_7_mean_obs_sold"])
    )
    open_df["regime_rolling_14_uncensored"] = (
        open_df.groupby(["item_id", "is_weekend"])["unconstrained_demand_est"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
        .fillna(open_df["rolling_7_mean_uncensored"])
    )

    return open_df.sort_values(["service_date", "meal_slot", "item_id"]).reset_index(drop=True)


def chronological_split(
    feat_df: pd.DataFrame,
    start_date: str,
    train_days: int = 35,
    val_days: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split strictly chronologically into Train, Validation, and Holdout sets."""
    base_dt = pd.to_datetime(start_date)
    val_start = base_dt + pd.Timedelta(days=train_days)
    holdout_start = val_start + pd.Timedelta(days=val_days)

    dt = pd.to_datetime(feat_df["service_date"])
    train_df = feat_df[dt < val_start].copy()
    val_df = feat_df[(dt >= val_start) & (dt < holdout_start)].copy()
    holdout_df = feat_df[dt >= holdout_start].copy()
    return train_df, val_df, holdout_df
