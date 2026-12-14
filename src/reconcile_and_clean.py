"""Inventory reconciliation, schema cleaning, closure overrides, and censoring uncensoring (FR-01, FR-03, NFR-03)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config_loader import ROOT_DIR, load_config


def _parse_mixed_date(val: Any) -> str:
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError(f"Unrecognized service_date format: {val!r}")


def load_manual_closures(config: Dict[str, Any], root: Path) -> Dict[str, str]:
    """Combine configured closure days with any manager-entered manual closure overrides (NFR-03)."""
    closures: Dict[str, str] = {
        c["date"]: c["reason"] for c in config.get("data", {}).get("closure_days", [])
    }
    override_path = root / "data" / "processed" / "manual_closures.csv"
    if override_path.exists():
        ov = pd.read_csv(override_path)
        for _, row in ov.iterrows():
            d = _parse_mixed_date(row["service_date"])
            if bool(row.get("is_closed", True)):
                closures[d] = str(row.get("reason", "Manual manager closure override"))
            else:
                closures.pop(d, None)
    return closures


def save_manual_closure_override(
    service_date: str,
    reason: str,
    is_closed: bool = True,
    root: Path | None = None,
) -> Path:
    """Persist a manual closure day correction (NFR-03)."""
    base = root or ROOT_DIR
    proc_dir = base / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    override_path = proc_dir / "manual_closures.csv"
    d_norm = _parse_mixed_date(service_date)

    if override_path.exists():
        df = pd.read_csv(override_path)
        df = df[df["service_date"] != d_norm]
    else:
        df = pd.DataFrame(columns=["service_date", "is_closed", "reason", "updated_at"])

    new_row = pd.DataFrame(
        [
            {
                "service_date": d_norm,
                "is_closed": bool(is_closed),
                "reason": reason.strip() or "Manual closure override",
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        ]
    )
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(override_path, index=False)
    return override_path


def run_reconciliation_and_cleaning(
    config: Dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> Dict[str, Any]:
    """Clean raw log, verify FR-01 inventory balance, apply NFR-03 closures, and uncensor FR-03 demand."""
    cfg = config or load_config()
    root = root_dir or ROOT_DIR

    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    art_dir = root / "artifacts"
    proc_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_dir / "canteen_daily_log_raw.csv")
    cal_df = pd.read_csv(raw_dir / "event_calendar_raw.csv")
    spot_df = pd.read_csv(raw_dir / "spot_counts_2days.csv")

    cleaning_events: List[Dict[str, Any]] = []

    df = raw_df.copy()

    # 1. Standardize service_date
    parsed_dates = []
    for idx, val in df["service_date"].items():
        norm_d = _parse_mixed_date(val)
        if str(val).strip() != norm_d:
            cleaning_events.append(
                {
                    "row_index": int(idx),
                    "field": "service_date",
                    "raw_value": str(val),
                    "cleaned_value": norm_d,
                    "action": "Standardized mixed date format to ISO YYYY-MM-DD",
                }
            )
        parsed_dates.append(norm_d)
    df["service_date"] = parsed_dates

    # 2. Trim and normalize string categorical columns
    for col in ("meal_slot", "item_id", "price_band", "day_type"):
        for idx, val in df[col].items():
            cleaned = str(val).strip().lower() if col != "item_id" else str(val).strip().upper()
            if str(val) != cleaned:
                cleaning_events.append(
                    {
                        "row_index": int(idx),
                        "field": col,
                        "raw_value": str(val),
                        "cleaned_value": cleaned,
                        "action": "Normalized casing and stripped trailing whitespace",
                    }
                )
            df.at[idx, col] = cleaned

    df["documented_disposal"] = pd.to_numeric(df["documented_disposal"], errors="coerce").fillna(0).astype(int)
    df["disposal_reason"] = df["disposal_reason"].fillna("").astype(str)
    df["units_prepared"] = pd.to_numeric(df["units_prepared"], errors="raise").astype(int)
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="raise").astype(int)

    # 3. Recover missing leftover_units deterministically when prepared & sold are present
    df["leftover_was_missing"] = df["leftover_units"].isna()
    for idx in df.index[df["leftover_was_missing"]]:
        inferred_leftover = max(
            0,
            int(df.at[idx, "units_prepared"]) - int(df.at[idx, "units_sold"]) - int(df.at[idx, "documented_disposal"]),
        )
        cleaning_events.append(
            {
                "row_index": int(idx),
                "field": "leftover_units",
                "raw_value": "NaN",
                "cleaned_value": str(inferred_leftover),
                "action": "Imputed missing leftover_units via prepared - sold - documented_disposal",
            }
        )
        df.at[idx, "leftover_units"] = inferred_leftover
    df["leftover_units"] = pd.to_numeric(df["leftover_units"], errors="raise").astype(int)

    # 4. Merge calendar features (weather, exam_flag, planned_closure_flag)
    cal_df["service_date"] = cal_df["service_date"].apply(_parse_mixed_date)
    df = df.merge(
        cal_df[["service_date", "day_of_week", "exam_flag", "weather", "temp_c", "planned_closure_flag"]],
        on="service_date",
        how="left",
    )

    # 5. Apply NFR-03 manual closure day overrides
    closures = load_manual_closures(cfg, root)
    df["is_closure_day"] = df["service_date"].isin(closures.keys())
    df["closure_reason"] = df["service_date"].map(closures).fillna("")
    for idx in df.index[df["is_closure_day"] & (df["day_type"] != "closure")]:
        old_dt = df.at[idx, "day_type"]
        df.at[idx, "day_type"] = "closure"
        cleaning_events.append(
            {
                "row_index": int(idx),
                "field": "day_type",
                "raw_value": old_dt,
                "cleaned_value": "closure",
                "action": f"Applied NFR-03 closure override: {df.at[idx, 'closure_reason']}",
            }
        )

    # 6. FR-01 Inventory reconciliation check: prepared == sold + leftover (when no other disposal documented)
    df["expected_accounted"] = df["units_sold"] + df["leftover_units"] + df["documented_disposal"]
    df["reconciliation_diff"] = df["units_prepared"] - df["expected_accounted"]

    statuses = []
    for _, row in df.iterrows():
        if row["is_closure_day"] and row["units_prepared"] == 0 and row["reconciliation_diff"] == 0:
            statuses.append("CLOSED_DAY_ZERO")
        elif row["reconciliation_diff"] == 0 and row["documented_disposal"] > 0:
            statuses.append("RECONCILED_WITH_DISPOSAL")
        elif row["reconciliation_diff"] == 0:
            statuses.append("RECONCILED_OK")
        else:
            statuses.append("MISMATCH_AUDIT_REQUIRED")
    df["reconciliation_status"] = statuses

    # Enrich with item metadata from config
    items_cfg = cfg["items"]
    df["item_name"] = df["item_id"].map(lambda x: items_cfg[x]["name"])
    df["unit_cost"] = df["item_id"].map(lambda x: float(items_cfg[x]["unit_cost"]))
    df["selling_price"] = df["item_id"].map(lambda x: float(items_cfg[x]["selling_price"]))
    df["waste_disposal_cost"] = df["item_id"].map(lambda x: float(items_cfg[x]["waste_disposal_cost"]))
    df["shortage_penalty"] = df["item_id"].map(lambda x: float(items_cfg[x]["shortage_penalty"]))
    df["shelf_life_hours"] = df["item_id"].map(lambda x: float(items_cfg[x]["shelf_life_hours"]))
    df["perishability"] = df["item_id"].map(lambda x: items_cfg[x]["perishability"])
    df["max_batch_cap"] = df["item_id"].map(lambda x: int(items_cfg[x]["max_batch_cap"]))

    # 7. FR-03 Stock-out censoring detection & spot-count-calibrated uncensoring
    spot_df["service_date"] = spot_df["service_date"].apply(_parse_mixed_date)
    spot_df["item_id"] = spot_df["item_id"].str.strip().str.upper()
    spot_lookup = spot_df.set_index(["service_date", "item_id"])["observed_turnaways"].to_dict()

    df["observed_turnaways"] = [
        int(spot_lookup.get((r["service_date"], r["item_id"]), 0)) for _, r in df.iterrows()
    ]
    df["is_censored"] = (
        (~df["is_closure_day"])
        & (df["units_prepared"] > 0)
        & ((df["leftover_units"] <= 0) | (df["observed_turnaways"] > 0))
        & (df["units_sold"] >= df["units_prepared"] - df["documented_disposal"])
    ).astype(int)

    # Compute empirical spot-count uplift factor from the 2 observed spot count days
    if len(spot_df) > 0:
        spot_ratios = (spot_df["units_sold"] + spot_df["observed_turnaways"]) / spot_df["units_sold"].clip(lower=1)
        spot_uplift_mean = float(spot_ratios.mean())
    else:
        spot_uplift_mean = 1.18

    # Estimate per-item uncensored distribution (mu, sigma) from non-censored open days
    # and apply truncated-normal right-tail expectation blended with spot-count uplift
    open_uncensored = df[(~df["is_closure_day"]) & (df["is_censored"] == 0)]
    item_stats = (
        open_uncensored.groupby(["item_id", "day_type"])["units_sold"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    item_global = (
        df[~df["is_closure_day"]]
        .groupby("item_id")["units_sold"]
        .agg(["mean", "std"])
        .to_dict("index")
    )
    group_stats = {
        (r["item_id"], r["day_type"]): (float(r["mean"]), max(4.0, float(r["std"]) if pd.notna(r["std"]) else 8.0))
        for _, r in item_stats.iterrows()
        if r["count"] >= 2
    }

    uncensored_est: List[float] = []
    censoring_method: List[str] = []
    for _, row in df.iterrows():
        if row["is_closure_day"]:
            uncensored_est.append(0.0)
            censoring_method.append("closure_zero")
        elif row["is_censored"] == 0:
            uncensored_est.append(float(row["units_sold"]))
            censoring_method.append("observed_uncensored")
        elif row["observed_turnaways"] > 0:
            uncensored_est.append(float(row["units_sold"] + row["observed_turnaways"]))
            censoring_method.append("spot_count_direct")
        else:
            iid = row["item_id"]
            dt = row["day_type"]
            mu, sigma = group_stats.get(
                (iid, dt),
                (float(item_global[iid]["mean"]), max(5.0, float(item_global[iid]["std"] or 8.0))),
            )
            sold = float(row["units_sold"])
            # Adjust expected mean upwards if event or rainy snack
            if int(row["event_flag"]) == 1:
                mu = max(mu, sold * spot_uplift_mean)
            z = (sold - mu) / max(sigma, 1.0)
            # Inverse Mills ratio for right-censored normal tail E[D | D >= sold]
            sf = max(1e-4, float(norm.sf(z)))
            mills = float(norm.pdf(z)) / sf
            tobit_tail = max(sold + 1.0, mu + sigma * mills)
            spot_est = sold * spot_uplift_mean
            blended = round(0.5 * tobit_tail + 0.5 * spot_est, 1)
            uncensored_est.append(float(max(sold + 1.0, min(sold * 1.65, blended))))
            censoring_method.append("tobit_spot_calibrated")

    df["unconstrained_demand_est"] = uncensored_est
    df["censoring_method"] = censoring_method

    # Sort strictly by service_date, meal_slot, item_id (T3 time ordering)
    df = df.sort_values(["service_date", "meal_slot", "item_id"]).reset_index(drop=True)

    # Save cleaned dataset & reconciled item ledger
    cleaned_path = proc_dir / "canteen_cleaned.csv"
    ledger_path = art_dir / "reconciled_ledger.csv"
    df.to_csv(cleaned_path, index=False)

    ledger_cols = [
        "service_date",
        "meal_slot",
        "item_id",
        "item_name",
        "day_type",
        "event_flag",
        "units_prepared",
        "units_sold",
        "leftover_units",
        "documented_disposal",
        "disposal_reason",
        "reconciliation_diff",
        "reconciliation_status",
        "is_censored",
        "observed_turnaways",
        "unconstrained_demand_est",
        "censoring_method",
        "is_closure_day",
        "closure_reason",
    ]
    df[ledger_cols].to_csv(ledger_path, index=False)

    summary = {
        "total_rows": int(len(df)),
        "open_service_rows": int((~df["is_closure_day"]).sum()),
        "closure_rows": int(df["is_closure_day"].sum()),
        "cleaning_fixes_count": int(len(cleaning_events)),
        "reconciliation_counts": df["reconciliation_status"].value_counts().to_dict(),
        "censored_rows": int(df["is_censored"].sum()),
        "censoring_rate_open_pct": round(100.0 * float(df.loc[~df["is_closure_day"], "is_censored"].mean()), 2),
        "spot_count_uplift_mean": round(spot_uplift_mean, 4),
    }

    (proc_dir / "cleaning_log.json").write_text(
        json.dumps({"summary": summary, "events": cleaning_events}, indent=2),
        encoding="utf-8",
    )

    cleaning_md_lines = [
        "# Cleaning & Inventory Reconciliation Log (FR-01 / T2 / NFR-03)",
        "",
        f"- **Total rows processed**: {summary['total_rows']}",
        f"- **Open service rows**: {summary['open_service_rows']} | **Closure rows**: {summary['closure_rows']}",
        f"- **Censored stock-out rows**: {summary['censored_rows']} ({summary['censoring_rate_open_pct']}% of open-day item-services)",
        f"- **Spot-count empirical uplift multiplier**: `{summary['spot_count_uplift_mean']:.3f}x`",
        "",
        "## FR-01 Reconciliation Status Breakdown",
        "",
    ]
    for status, cnt in summary["reconciliation_counts"].items():
        cleaning_md_lines.append(f"- `{status}`: {cnt} rows")
    cleaning_md_lines.extend(["", "## Logged Schema & Closure Fixes", "", "| Row | Field | Raw | Cleaned | Action |", "|---:|---|---|---|---|"])
    for ev in cleaning_events:
        cleaning_md_lines.append(
            f"| {ev['row_index']} | `{ev['field']}` | `{ev['raw_value']}` | `{ev['cleaned_value']}` | {ev['action']} |"
        )
    (proc_dir / "cleaning_log.md").write_text("\n".join(cleaning_md_lines), encoding="utf-8")

    return {
        "cleaned_df": df,
        "summary": summary,
        "cleaned_path": cleaned_path,
        "ledger_path": ledger_path,
    }


if __name__ == "__main__":
    res = run_reconciliation_and_cleaning()
    print(json.dumps(res["summary"], indent=2))
