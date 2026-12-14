"""Command-Line Interface for Smart Canteen Food Waste Planner (ML-05, T6)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.acceptance_tests import run_acceptance_tests
from src.config_loader import DEFAULT_CONFIG_PATH, ROOT_DIR, load_config
from src.features import build_feature_table
from src.pipeline import run_full_pipeline
from src.policies import recommend_safe_quantity, run_policy_simulation
from src.reconcile_and_clean import save_manual_closure_override


def _load_overrides(root: Path) -> pd.DataFrame:
    path = root / "artifacts" / "manager_overrides.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(
        columns=[
            "timestamp",
            "service_date",
            "meal_slot",
            "item_id",
            "recommended_units",
            "override_units",
            "reason",
        ]
    )


def save_manager_override(
    service_date: str,
    meal_slot: str,
    item_id: str,
    recommended_units: int,
    override_units: int,
    reason: str,
    root: Path | None = None,
) -> Path:
    """Persist a manager prep override with justification (FR-05)."""
    base = root or ROOT_DIR
    if override_units < 0:
        raise ValueError("override_units cannot be negative")
    cfg_path = base / "config" / "project_config.yaml"
    cfg = load_config(cfg_path if cfg_path.exists() else DEFAULT_CONFIG_PATH)
    if item_id not in cfg["items"]:
        raise ValueError(f"Unknown item_id {item_id!r}. Valid IDs: {sorted(cfg['items'].keys())}")
    max_cap = int(cfg["items"][item_id]["max_batch_cap"])
    if override_units > max_cap:
        raise ValueError(
            f"NFR-01 food-safety cap exceeded: {override_units} > max_batch_cap={max_cap} for {item_id}"
        )

    art_dir = base / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    path = art_dir / "manager_overrides.csv"
    df = _load_overrides(base)
    new_row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "service_date": service_date,
                "meal_slot": meal_slot,
                "item_id": item_id,
                "recommended_units": int(recommended_units),
                "override_units": int(override_units),
                "reason": reason.strip() or "Manager local adjustment",
            }
        ]
    )
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def predict_next_service(
    service_date: str,
    meal_slot: str,
    event_flag: int = 0,
    exam_flag: int = 0,
    weather: str = "sunny",
    shortage_multiplier: float = 1.0,
    enforce_food_safety: bool = True,
    root: Path | None = None,
) -> pd.DataFrame:
    """Generate next-service item demand forecasts, uncertainty intervals, and safe prep advice."""
    base = root or ROOT_DIR
    cfg_path = base / "config" / "project_config.yaml"
    cfg = load_config(cfg_path if cfg_path.exists() else DEFAULT_CONFIG_PATH)

    try:
        d_obj = datetime.strptime(service_date, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"service_date must be YYYY-MM-DD, got {service_date!r}") from exc

    if meal_slot not in ("lunch", "evening_snack", "all"):
        raise ValueError("meal_slot must be 'lunch', 'evening_snack', or 'all'")
    if weather not in ("sunny", "cloudy", "rainy"):
        raise ValueError("weather must be 'sunny', 'cloudy', or 'rainy'")
    if event_flag not in (0, 1) or exam_flag not in (0, 1):
        raise ValueError("event_flag and exam_flag must be 0 or 1")
    if shortage_multiplier <= 0:
        raise ValueError("shortage_multiplier must be > 0")

    cleaned_path = base / "data" / "processed" / "canteen_cleaned.csv"
    model_path = base / "models" / "demand_forecaster_v1.joblib"
    if not cleaned_path.exists() or not model_path.exists():
        raise FileNotFoundError("Pipeline artifacts missing. Run `python cli.py pipeline` first.")

    cleaned_df = pd.read_csv(cleaned_path)
    feat_df = build_feature_table(cleaned_df)
    bundle = joblib.load(model_path)

    dow = d_obj.weekday()
    is_weekend = int(dow >= 5)
    if is_weekend:
        day_type = "weekend"
    elif event_flag == 1:
        day_type = "event"
    elif exam_flag == 1:
        day_type = "exam"
    else:
        day_type = "regular"

    temp_map = {"sunny": 29.0, "cloudy": 25.5, "rainy": 22.0}
    rows: List[Dict[str, Any]] = []
    for item_id, icfg in cfg["items"].items():
        if meal_slot != "all" and icfg["meal_slot"] != meal_slot:
            continue
        hist = feat_df[feat_df["item_id"] == item_id].sort_values("service_date")
        last_unc = float(hist["unconstrained_demand_est"].iloc[-1])
        lag7_unc = float(hist["unconstrained_demand_est"].iloc[-7]) if len(hist) >= 7 else last_unc
        r7_unc = float(hist["unconstrained_demand_est"].tail(7).mean())
        r7_std = float(hist["unconstrained_demand_est"].tail(7).std() or 6.0)
        r14_unc = float(hist["unconstrained_demand_est"].tail(14).mean())
        r7_obs = float(hist["units_sold"].tail(7).mean())
        r7_cens = float(hist["is_censored"].tail(7).mean())

        rows.append(
            {
                "service_date": service_date,
                "item_id": item_id,
                "item_name": icfg["name"],
                "meal_slot": icfg["meal_slot"],
                "price_band": icfg["price_band"],
                "day_type": day_type,
                "weather": weather,
                "day_of_week_num": dow,
                "is_weekend": is_weekend,
                "event_flag": event_flag,
                "exam_flag": exam_flag,
                "temp_c": temp_map[weather],
                "unit_cost": float(icfg["unit_cost"]),
                "selling_price": float(icfg["selling_price"]),
                "waste_disposal_cost": float(icfg["waste_disposal_cost"]),
                "shortage_penalty": float(icfg["shortage_penalty"]) * float(shortage_multiplier),
                "shelf_life_hours": float(icfg["shelf_life_hours"]),
                "perishability": icfg["perishability"],
                "max_batch_cap": int(icfg["max_batch_cap"]),
                "lag_1_uncensored": last_unc,
                "lag_7_uncensored": lag7_unc,
                "rolling_7_mean_uncensored": r7_unc,
                "rolling_7_std_uncensored": r7_std,
                "rolling_14_mean_uncensored": r14_unc,
                "rolling_7_mean_obs_sold": r7_obs,
                "rolling_7_censor_rate": r7_cens,
            }
        )

    pred_input = pd.DataFrame(rows)
    unc_preds = bundle.predict_with_uncertainty(pred_input)
    out = pd.concat([pred_input.reset_index(drop=True), unc_preds.reset_index(drop=True)], axis=1)

    recs, taus, caps, reasons = [], [], [], []
    for _, r in out.iterrows():
        rec = recommend_safe_quantity(
            pred_mean=float(r["pred_mean"]),
            pred_std=float(r["pred_std"]),
            pred_q50=float(r["pred_q50"]),
            pred_q75=float(r["pred_q75"]),
            pred_q90=float(r["pred_q90"]),
            unit_cost=float(r["unit_cost"]),
            selling_price=float(r["selling_price"]),
            waste_disposal_cost=float(r["waste_disposal_cost"]),
            shortage_penalty=float(r["shortage_penalty"]),
            shelf_life_hours=float(r["shelf_life_hours"]),
            perishability=str(r["perishability"]),
            max_batch_cap=int(r["max_batch_cap"]),
            enforce_food_safety=enforce_food_safety,
        )
        recs.append(rec["recommended_prep_units"])
        taus.append(rec["critical_fractile"])
        caps.append(rec["safety_capped"])
        reasons.append(rec["safety_reason"])

    out["critical_fractile"] = taus
    out["recommended_prep_units"] = recs
    out["safety_capped"] = caps
    out["safety_note"] = reasons
    return out


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ML-05 Smart Canteen Food Waste Planner CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pipe = sub.add_parser("pipeline", help="Run full data, model, simulation, and verification pipeline")
    p_pipe.add_argument("--regenerate-raw", action="store_true", help="Regenerate synthetic raw files")

    p_pred = sub.add_parser("predict", help="Forecast next-service demand and safe prep quantities")
    p_pred.add_argument("--date", required=True, help="Service date YYYY-MM-DD")
    p_pred.add_argument("--slot", default="all", choices=["lunch", "evening_snack", "all"])
    p_pred.add_argument("--event", type=int, default=0, choices=[0, 1])
    p_pred.add_argument("--exam", type=int, default=0, choices=[0, 1])
    p_pred.add_argument("--weather", default="sunny", choices=["sunny", "cloudy", "rainy"])
    p_pred.add_argument("--penalty-mult", type=float, default=1.0)

    p_sim = sub.add_parser("simulate", help="Simulate 3 policies under custom shortage penalty multiplier")
    p_sim.add_argument("--penalty-mult", type=float, default=1.0)

    sub.add_parser("verify", help="Run AT-01, AT-02, AT-03 acceptance tests")

    p_ov = sub.add_parser("override", help="Record a manager prep quantity override (FR-05)")
    p_ov.add_argument("--date", required=True)
    p_ov.add_argument("--slot", required=True, choices=["lunch", "evening_snack"])
    p_ov.add_argument("--item", required=True)
    p_ov.add_argument("--recommended", type=int, required=True)
    p_ov.add_argument("--override-units", type=int, required=True)
    p_ov.add_argument("--reason", required=True)

    p_cl = sub.add_parser("closure", help="Add/correct an unusual closure day (NFR-03)")
    p_cl.add_argument("--date", required=True)
    p_cl.add_argument("--reason", required=True)
    p_cl.add_argument("--open", action="store_true", help="Mark date as open instead of closed")

    args = parser.parse_args(argv)
    try:
        if args.command == "pipeline":
            res = run_full_pipeline(regenerate_raw=args.regenerate_raw)
            print(json.dumps({"status": "ok", "acceptance_all_passed": res["acceptance_tests"]["all_passed"]}, indent=2))
        elif args.command == "predict":
            df = predict_next_service(
                service_date=args.date,
                meal_slot=args.slot,
                event_flag=args.event,
                exam_flag=args.exam,
                weather=args.weather,
                shortage_multiplier=args.penalty_mult,
            )
            cols = [
                "item_id",
                "item_name",
                "meal_slot",
                "pred_mean",
                "pred_q10",
                "pred_q90",
                "critical_fractile",
                "recommended_prep_units",
                "safety_capped",
            ]
            print(df[cols].to_string(index=False))
        elif args.command == "simulate":
            res = run_policy_simulation(shortage_multiplier=args.penalty_mult)
            print(res["summary_df"].to_string(index=False))
        elif args.command == "verify":
            res = run_acceptance_tests()
            print(json.dumps(res, indent=2))
            return 0 if res["all_passed"] else 2
        elif args.command == "override":
            path = save_manager_override(
                service_date=args.date,
                meal_slot=args.slot,
                item_id=args.item,
                recommended_units=args.recommended,
                override_units=args.override_units,
                reason=args.reason,
            )
            print(f"Saved override to {path}")
        elif args.command == "closure":
            path = save_manual_closure_override(
                service_date=args.date,
                reason=args.reason,
                is_closed=not args.open,
            )
            print(f"Saved closure override to {path}. Re-run `python cli.py pipeline` to apply.")
    except (ValueError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
