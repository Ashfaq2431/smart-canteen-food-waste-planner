"""Exploratory Data Analysis, data validity checks, and labelled visualizations (T3, Section 12.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

from src.config_loader import ROOT_DIR, load_config


def run_eda(
    cleaned_df: pd.DataFrame | None = None,
    config: Dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> Dict[str, Any]:
    """Perform EDA, document validity/leakage checks, and save 3+ labelled charts."""
    cfg = config or load_config()
    root = root_dir or ROOT_DIR
    proc_dir = root / "data" / "processed"
    fig_dir = root / "artifacts" / "figures"
    art_dir = root / "artifacts"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = cleaned_df.copy() if cleaned_df is not None else pd.read_csv(proc_dir / "canteen_cleaned.csv")
    raw_df = pd.read_csv(root / "data" / "raw" / "canteen_daily_log_raw.csv")

    df["service_date_dt"] = pd.to_datetime(df["service_date"])
    open_df = df[~df["is_closure_day"]].copy()

    # 1. Missingness report (raw vs cleaned)
    raw_missing = raw_df.isna().sum().to_dict()
    cleaned_missing = df.isna().sum().to_dict()

    # 2. Summary statistics by item & by day_type
    item_summary = (
        open_df.groupby(["item_id", "item_name", "meal_slot"])
        .agg(
            days=("service_date", "count"),
            avg_prepared=("units_prepared", "mean"),
            avg_sold=("units_sold", "mean"),
            avg_leftover=("leftover_units", "mean"),
            avg_uncensored_est=("unconstrained_demand_est", "mean"),
            std_uncensored=("unconstrained_demand_est", "std"),
            censored_days=("is_censored", "sum"),
        )
        .reset_index()
    )
    item_summary["censoring_pct"] = (100.0 * item_summary["censored_days"] / item_summary["days"]).round(1)
    item_summary.to_csv(art_dir / "eda_item_summary.csv", index=False)

    # 3. Outlier & surprising demand day detection (z-score > 2.5 on item-level uncensored demand)
    open_df["item_z"] = open_df.groupby("item_id")["unconstrained_demand_est"].transform(
        lambda s: (s - s.mean()) / max(s.std(), 1.0)
    )
    outliers_df = open_df[open_df["item_z"].abs() >= 2.0][
        ["service_date", "item_id", "item_name", "day_type", "weather", "units_prepared", "units_sold", "unconstrained_demand_est", "item_z"]
    ].sort_values("item_z", ascending=False)
    outliers_df.to_csv(art_dir / "eda_outliers.csv", index=False)

    surprising_day = cfg["data"]["surprising_demand_day"]
    surprise_rows = open_df[open_df["service_date"] == surprising_day][
        ["item_id", "item_name", "meal_slot", "units_prepared", "units_sold", "unconstrained_demand_est"]
    ].to_dict("records")

    # 4. Time ordering & leakage risk verification
    is_sorted = bool(
        df.sort_values(["service_date", "meal_slot", "item_id"]).index.equals(df.index)
    )

    sns.set_theme(style="whitegrid", context="notebook")

    # Visualization 1: Daily Total Demand vs Prepared Units + Censored & Surprising Days
    daily_agg = (
        df.groupby("service_date_dt")
        .agg(
            total_prepared=("units_prepared", "sum"),
            total_sold=("units_sold", "sum"),
            total_uncensored=("unconstrained_demand_est", "sum"),
            censored_items=("is_censored", "sum"),
            is_closure=("is_closure_day", "max"),
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=160)
    ax.plot(daily_agg["service_date_dt"], daily_agg["total_prepared"], label="Total Units Prepared", color="#1f77b4", linewidth=2.0)
    ax.plot(daily_agg["service_date_dt"], daily_agg["total_sold"], label="Observed Units Sold", color="#2ca02c", linewidth=2.0, linestyle="--")
    ax.plot(daily_agg["service_date_dt"], daily_agg["total_uncensored"], label="Uncensored Demand Estimate", color="#d62728", linewidth=2.0, alpha=0.85)

    # Highlight closure days and surprising demand day
    closures = daily_agg[daily_agg["is_closure"]]
    if len(closures) > 0:
        ax.scatter(closures["service_date_dt"], closures["total_sold"], color="#7f7f7f", marker="X", s=90, zorder=5, label="Closure Days (NFR-03)")

    surprise_dt = pd.to_datetime(surprising_day)
    s_row = daily_agg[daily_agg["service_date_dt"] == surprise_dt]
    if len(s_row) > 0:
        sy = float(s_row["total_uncensored"].iloc[0])
        ax.annotate(
            f"Surprising Demand Day\n({surprising_day}: Hackathon + Rain)",
            xy=(surprise_dt, sy),
            xytext=(surprise_dt - pd.Timedelta(days=12), sy + 45),
            arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.5),
            fontsize=8.5,
            fontweight="bold",
            color="#5b2c6f",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f5eef8", ec="#9467bd"),
        )

    ax.axvline(pd.to_datetime(cfg["data"]["start_date"]) + pd.Timedelta(days=35), color="#444", linestyle=":", linewidth=1.3, label="Train/Val Split (Day 35)")
    ax.axvline(pd.to_datetime(cfg["data"]["start_date"]) + pd.Timedelta(days=42), color="#000", linestyle="-.", linewidth=1.3, label="Holdout Start (Day 42)")
    ax.set_title("Figure 1: Daily Canteen Prepared vs. Observed Sales vs. Uncensored Demand (56 Days)", fontweight="bold")
    ax.set_xlabel("Service Date")
    ax.set_ylabel("Total Daily Units (All 6 Items)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    plt.tight_layout()
    fig1_path = fig_dir / "fig1_demand_timeseries_censoring.png"
    plt.savefig(fig1_path, dpi=160)
    plt.close(fig)

    # Visualization 2: Demand Distributions by Item and Day Type
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    sns.boxplot(
        data=open_df,
        x="item_id",
        y="unconstrained_demand_est",
        hue="meal_slot",
        ax=axes[0],
        palette="Set2",
    )
    axes[0].set_title("Figure 2A: Uncensored Demand Distribution by Item & Meal Slot", fontweight="bold", fontsize=10)
    axes[0].set_xlabel("Menu Item ID")
    axes[0].set_ylabel("Estimated Unconstrained Demand (Units)")
    axes[0].legend(title="Meal Slot", fontsize=8)

    day_order = ["regular", "exam", "event", "weekend"]
    present_days = [d for d in day_order if d in open_df["day_type"].unique()]
    sns.barplot(
        data=open_df,
        x="day_type",
        y="unconstrained_demand_est",
        hue="meal_slot",
        order=present_days,
        ax=axes[1],
        palette="viridis",
        errorbar="sd",
    )
    axes[1].set_title("Figure 2B: Mean Demand (+/- 1 SD) by Day Type & Meal Slot", fontweight="bold", fontsize=10)
    axes[1].set_xlabel("Day Type")
    axes[1].set_ylabel("Mean Demand (Units)")
    axes[1].legend(title="Meal Slot", fontsize=8)

    plt.tight_layout()
    fig2_path = fig_dir / "fig2_eda_distributions_by_slot_daytype.png"
    plt.savefig(fig2_path, dpi=160)
    plt.close(fig)

    # Visualization 3: Stock-out Censoring Rate & Inventory Reconciliation Audit
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    cens_plot = item_summary.sort_values("censoring_pct", ascending=True)
    bars = axes[0].barh(cens_plot["item_name"], cens_plot["censoring_pct"], color="#e67e22", edgecolor="#a04000")
    axes[0].set_title("Figure 3A: Stock-Out Censoring Rate by Menu Item (%)", fontweight="bold", fontsize=10)
    axes[0].set_xlabel("Censored Open-Service Days (%)")
    axes[0].set_xlim(0, max(65, float(cens_plot["censoring_pct"].max()) + 12))
    for bar, val in zip(bars, cens_plot["censoring_pct"]):
        axes[0].text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)

    recon_counts = df["reconciliation_status"].value_counts()
    axes[1].bar(recon_counts.index, recon_counts.values, color=["#27ae60", "#3498db", "#7f8c8d", "#c0392b"][: len(recon_counts)])
    axes[1].set_title("Figure 3B: FR-01 Inventory Reconciliation Audit Counts", fontweight="bold", fontsize=10)
    axes[1].set_ylabel("Number of Item-Service Rows")
    axes[1].tick_params(axis="x", rotation=18)
    for idx_b, val in enumerate(recon_counts.values):
        axes[1].text(idx_b, val + 4, str(val), ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig3_path = fig_dir / "fig3_censoring_and_reconciliation.png"
    plt.savefig(fig3_path, dpi=160)
    plt.close(fig)

    eda_summary = {
        "raw_missing_counts": {k: int(v) for k, v in raw_missing.items() if v > 0},
        "cleaned_missing_counts": {k: int(v) for k, v in cleaned_missing.items() if v > 0},
        "is_strictly_time_ordered": is_sorted,
        "num_outliers_z2": int(len(outliers_df)),
        "surprising_demand_day": surprising_day,
        "surprising_demand_note": cfg["data"]["surprising_demand_note"],
        "surprising_day_items": surprise_rows,
        "figures": [str(fig1_path), str(fig2_path), str(fig3_path)],
        "leakage_risks_mitigated": [
            "All rolling/lag features use .shift(1) strictly within item_id sorted by service_date.",
            "Train (days 1-35), Validation (days 36-42), and Holdout (days 43-56) split strictly chronologically without shuffling.",
            "units_prepared, leftover_units, and same-day units_sold are excluded from prediction features.",
            "synthetic_latent_eval_only.csv is isolated solely for holdout policy cost auditing and never enters feature engineering or training.",
        ],
    }

    (art_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    return eda_summary


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps(summary, indent=2))
