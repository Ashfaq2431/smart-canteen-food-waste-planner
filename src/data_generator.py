"""Transparent synthetic data generator for ML-05 Smart Canteen Food Waste Planner.

Generates:
  1. data/raw/event_calendar_raw.csv
  2. data/raw/canteen_daily_log_raw.csv (with intentional schema quirks & documented anomalies)
  3. data/raw/spot_counts_2days.csv (2 days of observed counter turn-aways during stock-outs)
  4. data/raw/synthetic_latent_eval_only.csv (ground-truth latent demand used ONLY for policy simulation evaluation)
  5. data/DATA_MANIFEST.md and data/manifest.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config_loader import ROOT_DIR, load_config


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_raw_datasets(
    config: Dict[str, Any] | None = None,
    output_dir: Path | None = None,
    overwrite: bool = True,
) -> Dict[str, Path]:
    """Generate unchanged raw records, event calendar, 2-day spot counts, and manifest."""
    cfg = config or load_config()
    root = output_dir or ROOT_DIR
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(cfg["project"]["random_seed"]))
    start_date = datetime.strptime(cfg["data"]["start_date"], "%Y-%m-%d").date()
    num_days = int(cfg["data"]["num_days"])
    spot_days = set(cfg["data"]["spot_count_days"])
    surprising_day = cfg["data"]["surprising_demand_day"]
    closure_map = {c["date"]: c["reason"] for c in cfg["data"]["closure_days"]}

    # 1. Build Event Calendar (56 days)
    cal_rows: List[Dict[str, Any]] = []
    for d_idx in range(num_days):
        cur_date = start_date + timedelta(days=d_idx)
        date_str = cur_date.isoformat()
        dow = cur_date.weekday()  # 0=Mon .. 6=Sun
        is_weekend = dow >= 5

        # Realistic campus exam week (Days 18-24) and mid-term (Days 45-49)
        exam_flag = 1 if (17 <= d_idx <= 23 or 44 <= d_idx <= 48) and not is_weekend else 0

        # Campus events on specific days (including spot count days & holdout)
        planned_event_days = {4, 11, 16, 28, 33, 39, 43, 51}
        event_flag = 1 if d_idx in planned_event_days else 0

        if date_str in closure_map:
            day_type = "closure"
        elif is_weekend:
            day_type = "weekend"
        elif event_flag == 1:
            day_type = "event"
        elif exam_flag == 1:
            day_type = "exam"
        else:
            day_type = "regular"

        # Weather simulation
        w_roll = rng.random()
        if date_str == surprising_day:
            weather = "rainy"
            temp_c = 21.5
        elif w_roll < 0.55:
            weather = "sunny"
            temp_c = round(float(rng.normal(29.0, 2.2)), 1)
        elif w_roll < 0.80:
            weather = "cloudy"
            temp_c = round(float(rng.normal(25.5, 1.8)), 1)
        else:
            weather = "rainy"
            temp_c = round(float(rng.normal(22.5, 1.6)), 1)

        # Ensure spot count days have active events or brisk demand to showcase censoring
        if date_str in spot_days:
            event_flag = 1
            day_type = "event"

        cal_rows.append(
            {
                "service_date": date_str,
                "day_of_week": cur_date.strftime("%a"),
                "day_type": day_type,
                "event_flag": event_flag,
                "exam_flag": exam_flag,
                "weather": weather,
                "temp_c": temp_c,
                "planned_closure_flag": 1 if date_str == "2026-08-15" else 0,
                "closure_note": "Independence Day Campus Holiday" if date_str == "2026-08-15" else "",
            }
        )

    cal_df = pd.DataFrame(cal_rows)
    cal_path = raw_dir / "event_calendar_raw.csv"

    # 2. Generate Daily Canteen Service Log + 2-Day Spot Counts
    log_rows: List[Dict[str, Any]] = []
    spot_rows: List[Dict[str, Any]] = []
    latent_rows: List[Dict[str, Any]] = []

    items_cfg = cfg["items"]
    dow_multipliers = {0: 1.04, 1: 1.08, 2: 1.05, 3: 1.00, 4: 0.96, 5: 0.52, 6: 0.42}

    # Track historical observed sales per item (separated by weekday vs weekend) for manager's past prep rule
    recent_sales_history: Dict[tuple, List[int]] = {
        (item_id, wk): [] for item_id in items_cfg for wk in (False, True)
    }

    for _, cal in cal_df.iterrows():
        date_str = cal["service_date"]
        d_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
        dow = d_obj.weekday()
        is_wknd = dow >= 5
        day_type = cal["day_type"]
        event_flag = int(cal["event_flag"])
        exam_flag = int(cal["exam_flag"])
        weather = cal["weather"]

        is_closed = date_str in closure_map

        for item_id, icfg in items_cfg.items():
            base = float(icfg["base_demand"])
            slot = icfg["meal_slot"]
            price_band = icfg["price_band"]

            if is_closed:
                # Raw log sometimes records 0s or missed closure notes (2026-09-04 unplanned!)
                units_prepared = 0
                units_sold = 0
                leftover_units = 0
                true_demand = 0
                documented_disposal = 0
                disposal_reason = ""
            else:
                mult = dow_multipliers[dow]
                if event_flag == 1:
                    mult *= 1.32 if slot == "evening_snack" else 1.24
                if exam_flag == 1:
                    # Students rush lunch, stay late for evening snacks/tea
                    mult *= 0.88 if slot == "lunch" else 1.18
                if weather == "rainy":
                    # Rain increases hot snacks & chai, slightly reduces cold rice bowls
                    if item_id in ("ITEM-05", "ITEM-06", "ITEM-04"):
                        mult *= 1.20
                    elif item_id == "ITEM-03":
                        mult *= 0.78
                    else:
                        mult *= 0.95

                # Surprising demand day (2026-09-18): unannounced hackathon + heavy rain
                if date_str == surprising_day:
                    if slot == "evening_snack":
                        mult *= 1.65
                    elif item_id == "ITEM-01":
                        mult *= 1.28

                # Mild menu popularity drift over the 8-week semester
                day_num = (d_obj - start_date).days
                trend = 1.0 + (0.08 * (day_num / num_days) if item_id in ("ITEM-01", "ITEM-05") else -0.04 * (day_num / num_days))

                mean_demand = max(5.0, base * mult * trend)
                true_demand = int(max(1, round(rng.normal(mean_demand, mean_demand * 0.11))))

                # Manager's naive historical prep rule (anchors on weekday baseline + recent sales + 6% buffer)
                # Keeps healthy leftovers on regular days, but under-prepares on event/rainy/surprise peaks!
                hist = recent_sales_history[(item_id, is_wknd)]
                anchor = base * dow_multipliers[dow] * 1.04
                if len(hist) >= 3:
                    naive_prep = int(round((0.5 * anchor + 0.5 * np.mean(hist[-5:]) * 1.06) * rng.uniform(0.97, 1.05)))
                else:
                    naive_prep = int(round(anchor))

                # Manager under-prepares on event/rainy days because rolling mean lags!
                units_prepared = max(10, min(int(icfg["max_batch_cap"]), naive_prep))

                # Realized sales are right-censored at units_prepared
                raw_sold = min(true_demand, units_prepared)
                documented_disposal = 0
                disposal_reason = ""

                # Inject 3 documented quality/spillage disposals
                if (date_str == "2026-08-19" and item_id == "ITEM-02") or (
                    date_str == "2026-09-02" and item_id == "ITEM-01"
                ) or (date_str == "2026-09-14" and item_id == "ITEM-06"):
                    if units_prepared - raw_sold >= 4:
                        documented_disposal = 3
                        disposal_reason = "Dropped tray / quality hold discard"

                units_sold = raw_sold
                leftover_units = units_prepared - units_sold - documented_disposal
                recent_sales_history[(item_id, is_wknd)].append(units_sold)

                # Record observed spot counts on the 2 designated spot count days
                if date_str in spot_days and units_sold == units_prepared and true_demand > units_prepared:
                    turnaways = int(true_demand - units_prepared)
                    # Add tiny realistic manual counting noise (+-1)
                    obs_turnaways = max(1, turnaways + int(rng.integers(-1, 2)))
                    mins_before_close = int(min(75, max(8, round(obs_turnaways * 1.4))))
                    spot_rows.append(
                        {
                            "service_date": date_str,
                            "meal_slot": slot,
                            "item_id": item_id,
                            "units_prepared": units_prepared,
                            "units_sold": units_sold,
                            "observed_turnaways": obs_turnaways,
                            "stockout_mins_before_close": mins_before_close,
                            "observer_id": "OBS-INTERN-01" if date_str == "2026-08-21" else "OBS-MANAGER-02",
                            "spot_count_notes": "Manual queue tally after stock-out sign posted",
                        }
                    )

            latent_rows.append(
                {
                    "service_date": date_str,
                    "meal_slot": slot,
                    "item_id": item_id,
                    "true_unconstrained_demand": true_demand,
                    "was_censored_truth": int((not is_closed) and (true_demand > units_prepared)),
                }
            )

            log_rows.append(
                {
                    "service_date": date_str,
                    "meal_slot": slot,
                    "item_id": item_id,
                    "units_prepared": units_prepared,
                    "units_sold": units_sold,
                    "leftover_units": leftover_units,
                    "documented_disposal": documented_disposal,
                    "disposal_reason": disposal_reason,
                    "price_band": price_band,
                    "event_flag": event_flag,
                    "day_type": day_type if date_str != "2026-09-04" else "regular",  # unplanned closure logged wrong initially!
                }
            )

    raw_df = pd.DataFrame(log_rows)

    # Inject realistic raw schema & ledger inconsistencies (T2 & FR-01 demonstration)
    # 1. Mixed date format on 3 rows
    for idx in [12, 77, 145]:
        dt = datetime.strptime(raw_df.loc[idx, "service_date"], "%Y-%m-%d")
        raw_df.loc[idx, "service_date"] = dt.strftime("%d/%m/%Y")

    # 2. Trailing spaces / casing on 4 rows
    raw_df.loc[25, "meal_slot"] = "Lunch "
    raw_df.loc[64, "meal_slot"] = "EVENING_SNACK"
    raw_df.loc[103, "price_band"] = "Premium "
    raw_df.loc[190, "day_type"] = "Exam "

    # 3. Missing leftover_units on 3 rows (recoverable via prepared - sold - disposal)
    raw_df["leftover_units"] = raw_df["leftover_units"].astype(object)
    for idx in [38, 118, 224]:
        raw_df.loc[idx, "leftover_units"] = np.nan

    # 4. Unexplained ledger discrepancies on 2 rows (FR-01 audit catch: prepared != sold + leftover with disposal=0)
    raw_df.loc[88, "leftover_units"] = int(raw_df.loc[88, "leftover_units"]) + 5
    raw_df.loc[172, "units_sold"] = max(0, int(raw_df.loc[172, "units_sold"]) - 4)

    raw_log_path = raw_dir / "canteen_daily_log_raw.csv"
    spot_path = raw_dir / "spot_counts_2days.csv"
    latent_path = raw_dir / "synthetic_latent_eval_only.csv"

    if overwrite or not cal_path.exists():
        cal_df.to_csv(cal_path, index=False)
    if overwrite or not raw_log_path.exists():
        raw_df.to_csv(raw_log_path, index=False)
    if overwrite or not spot_path.exists():
        pd.DataFrame(spot_rows).to_csv(spot_path, index=False)
    if overwrite or not latent_path.exists():
        pd.DataFrame(latent_rows).to_csv(latent_path, index=False)

    # Write Data Manifest (T2 & Section 13 requirement)
    manifest = {
        "project_code": cfg["project"]["code"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_type": "Transparent synthetic canteen demand log + 2-day observed spot counts (SRS Section 05 compliant)",
        "license": "CC-BY-4.0 / Academic Use Only (Synthetically generated for ML-05)",
        "random_seed": cfg["project"]["random_seed"],
        "files": {
            "canteen_daily_log_raw.csv": {
                "rows": int(len(raw_df)),
                "sha256": _sha256(raw_log_path),
                "immutable_raw": True,
            },
            "event_calendar_raw.csv": {
                "rows": int(len(cal_df)),
                "sha256": _sha256(cal_path),
                "immutable_raw": True,
            },
            "spot_counts_2days.csv": {
                "rows": int(len(spot_rows)),
                "sha256": _sha256(spot_path),
                "immutable_raw": True,
            },
            "synthetic_latent_eval_only.csv": {
                "rows": int(len(latent_rows)),
                "sha256": _sha256(latent_path),
                "note": "Evaluation-only ground truth; strictly excluded from feature engineering and model training.",
            },
        },
        "injected_raw_anomalies": {
            "mixed_date_formats": 3,
            "whitespace_casing_inconsistencies": 4,
            "missing_leftover_units": 3,
            "unexplained_ledger_mismatches": 2,
            "documented_disposals": 3,
            "unplanned_closure_logged_as_regular": "2026-09-04",
            "surprising_demand_day": surprising_day,
        },
    }

    manifest_json_path = root / "data" / "manifest.json"
    manifest_json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest_md = f"""# Data Source & Provenance Manifest (ML-05)

- **Project**: {cfg['project']['code']} — {cfg['project']['title']}
- **Source Classification (SRS Section 05)**: Transparent synthetic daily canteen log over {num_days} days (8 weeks) paired with 2 days of observed counter spot counts (`2026-08-21`, `2026-09-11`).
- **License & Permissions**: Synthetically generated academic dataset (CC-BY-4.0) with deterministic seed `{cfg['project']['random_seed']}`. No personally identifiable student or staff data is collected.
- **Immutability Rule (T2 / CP-2)**: Files inside `data/raw/` are never modified after creation. Observed sales are never overwritten or fabricated; stock-out censoring is modeled explicitly in `data/processed/`.

## Raw File Inventory

| File | Rows | SHA-256 (prefix) | Purpose |
|---|---:|---|---|
| `data/raw/canteen_daily_log_raw.csv` | {len(raw_df)} | `{manifest['files']['canteen_daily_log_raw.csv']['sha256'][:16]}...` | Daily item-level prep, sales, leftover, and disposal log |
| `data/raw/event_calendar_raw.csv` | {len(cal_df)} | `{manifest['files']['event_calendar_raw.csv']['sha256'][:16]}...` | Exam schedules, events, weather, and planned closures |
| `data/raw/spot_counts_2days.csv` | {len(spot_rows)} | `{manifest['files']['spot_counts_2days.csv']['sha256'][:16]}...` | 2 days of manual queue turn-away counts during stock-outs |
| `data/raw/synthetic_latent_eval_only.csv` | {len(latent_rows)} | `{manifest['files']['synthetic_latent_eval_only.csv']['sha256'][:16]}...` | Holdout policy simulation audit truth (never used in training) |

## Schema Fields
`service_date`, `meal_slot`, `item_id`, `units_prepared`, `units_sold`, `leftover_units`, `documented_disposal`, `disposal_reason`, `price_band`, `event_flag`, `day_type`.
"""
    manifest_md_path = root / "data" / "DATA_MANIFEST.md"
    manifest_md_path.write_text(manifest_md, encoding="utf-8")

    return {
        "raw_log": raw_log_path,
        "calendar": cal_path,
        "spot_counts": spot_path,
        "latent_eval": latent_path,
        "manifest_json": manifest_json_path,
        "manifest_md": manifest_md_path,
    }


if __name__ == "__main__":
    paths = generate_raw_datasets()
    for name, path in paths.items():
        print(f"{name}: {path}")
