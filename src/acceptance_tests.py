"""Automated Acceptance Test verification and evidence logging (AT-01, AT-02, AT-03)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.config_loader import ROOT_DIR, load_config
from src.policies import compute_critical_fractile, recommend_safe_quantity, simulate_single_day_costs


def run_acceptance_tests(
    config: Dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run AT-01, AT-02, and AT-03 against trained model and holdout predictions; write evidence logs."""
    cfg = config or load_config()
    root = root_dir or ROOT_DIR
    art_dir = root / "artifacts"
    model_dir = root / "models"

    holdout_df = pd.read_csv(art_dir / "holdout_predictions.csv")
    cleaned_df = pd.read_csv(root / "data" / "processed" / "canteen_cleaned.csv")
    bundle = joblib.load(model_dir / "demand_forecaster_v1.joblib")

    # ------------------------------------------------------------------
    # AT-01: Best-selling item sells out early (censoring awareness)
    # ------------------------------------------------------------------
    censored_open = cleaned_df[(~cleaned_df["is_closure_day"]) & (cleaned_df["is_censored"] == 1)]
    bestseller = censored_open[censored_open["item_id"] == "ITEM-05"]
    hold_censored = holdout_df[holdout_df["is_censored"] == 1]

    avg_obs_bestseller = float(bestseller["units_sold"].mean())
    avg_unc_bestseller = float(bestseller["unconstrained_demand_est"].mean())
    avg_champ_censored = float(hold_censored["pred_mean"].mean())
    avg_naive_censored = float(hold_censored["pred_naive_censored"].mean())

    at01_passed = bool(
        (avg_unc_bestseller > avg_obs_bestseller + 5.0)
        and (avg_champ_censored > avg_naive_censored + 3.0)
    )
    at01_result = {
        "test_id": "AT-01",
        "title": "A best-selling item sells out early",
        "passed": at01_passed,
        "evidence": {
            "bestseller_item": "ITEM-05 (Samosa Plate)",
            "censored_days_count": int(len(bestseller)),
            "mean_observed_sold_when_censored": round(avg_obs_bestseller, 2),
            "mean_uncensored_estimate_when_censored": round(avg_unc_bestseller, 2),
            "holdout_censored_champion_pred_mean": round(avg_champ_censored, 2),
            "holdout_censored_naive_censored_pred_mean": round(avg_naive_censored, 2),
            "censoring_uplift_delta": round(avg_champ_censored - avg_naive_censored, 2),
        },
        "conclusion": "Model does NOT equate observed sales with unconstrained demand; spot-count + Tobit uncensoring lifts censored forecasts above naive observed-sales predictions.",
    }

    # ------------------------------------------------------------------
    # AT-02: One planned event is cancelled
    # ------------------------------------------------------------------
    event_rows = holdout_df[holdout_df["event_flag"] == 1].copy()
    if len(event_rows) == 0:
        raise RuntimeError("No event_flag == 1 rows found in holdout_predictions.csv for AT-02")

    target_event_date = str(event_rows["service_date"].iloc[0])
    ev_day = event_rows[event_rows["service_date"] == target_event_date].copy()
    cancelled_day = ev_day.copy()
    cancelled_day["event_flag"] = 0
    cancelled_day["day_type"] = np.where(cancelled_day["is_weekend"] == 1, "weekend", "regular")

    pred_planned = bundle.predict_with_uncertainty(ev_day)
    pred_cancelled = bundle.predict_with_uncertainty(cancelled_day)

    at02_items: List[Dict[str, Any]] = []
    total_planned_prep = 0
    total_cancelled_prep = 0
    for idx in range(len(ev_day)):
        r = ev_day.iloc[idx]
        p_plan = pred_planned.iloc[idx]
        p_canc = pred_cancelled.iloc[idx]
        rec_plan = recommend_safe_quantity(
            pred_mean=float(p_plan["pred_mean"]),
            pred_std=float(p_plan["pred_std"]),
            pred_q50=float(p_plan["pred_q50"]),
            pred_q75=float(p_plan["pred_q75"]),
            pred_q90=float(p_plan["pred_q90"]),
            unit_cost=float(r["unit_cost"]),
            selling_price=float(r["selling_price"]),
            waste_disposal_cost=float(r["waste_disposal_cost"]),
            shortage_penalty=float(r["shortage_penalty"]),
            shelf_life_hours=float(r["shelf_life_hours"]),
            perishability=str(r["perishability"]),
            max_batch_cap=int(r["max_batch_cap"]),
            enforce_food_safety=True,
        )
        rec_canc = recommend_safe_quantity(
            pred_mean=float(p_canc["pred_mean"]),
            pred_std=float(p_canc["pred_std"]),
            pred_q50=float(p_canc["pred_q50"]),
            pred_q75=float(p_canc["pred_q75"]),
            pred_q90=float(p_canc["pred_q90"]),
            unit_cost=float(r["unit_cost"]),
            selling_price=float(r["selling_price"]),
            waste_disposal_cost=float(r["waste_disposal_cost"]),
            shortage_penalty=float(r["shortage_penalty"]),
            shelf_life_hours=float(r["shelf_life_hours"]),
            perishability=str(r["perishability"]),
            max_batch_cap=int(r["max_batch_cap"]),
            enforce_food_safety=True,
        )
        total_planned_prep += rec_plan["recommended_prep_units"]
        total_cancelled_prep += rec_canc["recommended_prep_units"]
        at02_items.append(
            {
                "item_id": r["item_id"],
                "item_name": r["item_name"],
                "planned_event_forecast": round(float(p_plan["pred_mean"]), 1),
                "cancelled_event_forecast": round(float(p_canc["pred_mean"]), 1),
                "planned_prep_units": rec_plan["recommended_prep_units"],
                "cancelled_prep_units": rec_canc["recommended_prep_units"],
                "prep_reduction": rec_plan["recommended_prep_units"] - rec_canc["recommended_prep_units"],
            }
        )

    at02_passed = bool(total_cancelled_prep < total_planned_prep)
    at02_result = {
        "test_id": "AT-02",
        "title": "One planned event is cancelled",
        "passed": at02_passed,
        "evidence": {
            "tested_event_date": target_event_date,
            "total_planned_prep_units": int(total_planned_prep),
            "total_cancelled_prep_units": int(total_cancelled_prep),
            "net_prep_reduction_units": int(total_planned_prep - total_cancelled_prep),
            "item_breakdown": at02_items,
        },
        "conclusion": "Cancelling the planned event immediately lowers demand forecasts and recommended prep quantities across menu items.",
    }

    # ------------------------------------------------------------------
    # AT-03: Mentor changes shortage penalty
    # ------------------------------------------------------------------
    realized = (
        holdout_df["true_unconstrained_demand"].values
        if "true_unconstrained_demand" in holdout_df.columns
        else holdout_df["unconstrained_demand_est"].values
    )
    penalty_scenarios = []
    for mult, label in [(0.5, "Low Penalty (0.5x)"), (1.0, "Baseline Penalty (1.0x)"), (2.5, "High Mentor Penalty (2.5x)")]:
        preps, taus = [], []
        for _, r in holdout_df.iterrows():
            s_pen = float(r["shortage_penalty"]) * mult
            rec = recommend_safe_quantity(
                pred_mean=float(r["pred_mean"]),
                pred_std=float(r["pred_std"]),
                pred_q50=float(r["pred_q50"]),
                pred_q75=float(r["pred_q75"]),
                pred_q90=float(r["pred_q90"]),
                unit_cost=float(r["unit_cost"]),
                selling_price=float(r["selling_price"]),
                waste_disposal_cost=float(r["waste_disposal_cost"]),
                shortage_penalty=s_pen,
                shelf_life_hours=float(r["shelf_life_hours"]),
                perishability=str(r["perishability"]),
                max_batch_cap=int(r["max_batch_cap"]),
                enforce_food_safety=True,
            )
            preps.append(rec["recommended_prep_units"])
            taus.append(rec["critical_fractile"])

        sim = simulate_single_day_costs(
            prep_qty=np.array(preps, dtype=float),
            realized_demand=realized,
            unit_cost=holdout_df["unit_cost"].values,
            selling_price=holdout_df["selling_price"].values,
            waste_disposal_cost=holdout_df["waste_disposal_cost"].values,
            shortage_penalty=holdout_df["shortage_penalty"].values * mult,
        )
        penalty_scenarios.append(
            {
                "scenario": label,
                "shortage_multiplier": mult,
                "mean_critical_fractile": round(float(np.mean(taus)), 4),
                "total_prep_units": int(sim["prep_qty"].sum()),
                "total_waste_units": int(sim["waste_units"].sum()),
                "total_lost_sales_units": int(sim["lost_sales_units"].sum()),
                "waste_cost_inr": round(float(sim["waste_cost"].sum()), 2),
                "lost_sales_cost_inr": round(float(sim["lost_sales_cost"].sum()), 2),
                "stockout_rate_pct": round(100.0 * float(sim["stockout_flag"].mean()), 1),
            }
        )

    at03_passed = bool(
        (penalty_scenarios[0]["total_prep_units"] < penalty_scenarios[1]["total_prep_units"] < penalty_scenarios[2]["total_prep_units"])
        and (penalty_scenarios[0]["total_lost_sales_units"] >= penalty_scenarios[2]["total_lost_sales_units"])
    )
    at03_result = {
        "test_id": "AT-03",
        "title": "Mentor changes shortage penalty",
        "passed": at03_passed,
        "evidence": {"scenarios": penalty_scenarios},
        "conclusion": "Increasing the shortage penalty raises the Newsvendor critical fractile and recommended prep quantities, trading higher waste cost for fewer stock-outs.",
    }

    report = {
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "model_version": cfg["project"]["model_version"],
        "all_passed": bool(at01_passed and at02_passed and at03_passed),
        "tests": [at01_result, at02_result, at03_result],
    }

    (art_dir / "acceptance_tests_evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Acceptance Test Evidence Log (ML-05)",
        "",
        f"- **Executed At**: `{report['executed_at']}`",
        f"- **Model Version**: `{report['model_version']}`",
        f"- **Overall Status**: `{'ALL PASSED' if report['all_passed'] else 'FAILED'}`",
        "",
    ]
    for t in report["tests"]:
        md_lines.append(f"## {t['test_id']}: {t['title']} — `{'PASS' if t['passed'] else 'FAIL'}`")
        md_lines.append(f"{t['conclusion']}")
        md_lines.append("")
        md_lines.append("```json")
        md_lines.append(json.dumps(t["evidence"], indent=2))
        md_lines.append("```")
        md_lines.append("")

    (art_dir / "acceptance_tests_evidence.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    out = run_acceptance_tests()
    print(json.dumps(out, indent=2))
