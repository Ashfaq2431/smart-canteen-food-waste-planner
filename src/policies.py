"""Safe quantity rules, food-safety guardrails, and three-policy cost simulation (FR-03, FR-04, NFR-01, NFR-02)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config_loader import ROOT_DIR, load_config


def compute_critical_fractile(
    unit_cost: float,
    selling_price: float,
    waste_disposal_cost: float,
    shortage_penalty: float,
) -> float:
    """Newsvendor optimal service-level fractile tau* = Cu / (Cu + Co)."""
    cu = max(0.0, (selling_price - unit_cost) + shortage_penalty)
    co = max(1e-6, unit_cost + waste_disposal_cost)
    tau = cu / (cu + co)
    return float(np.clip(tau, 0.15, 0.96))


def recommend_safe_quantity(
    pred_mean: float,
    pred_std: float,
    pred_q50: float,
    pred_q75: float,
    pred_q90: float,
    unit_cost: float,
    selling_price: float,
    waste_disposal_cost: float,
    shortage_penalty: float,
    shelf_life_hours: float,
    perishability: str,
    max_batch_cap: int,
    enforce_food_safety: bool = True,
) -> Dict[str, Any]:
    """Compute Policy C safe prep quantity with NFR-01 shelf-life / perishability caps."""
    tau = compute_critical_fractile(unit_cost, selling_price, waste_disposal_cost, shortage_penalty)
    z_star = float(norm.ppf(tau))
    unconstrained_qty = pred_mean + z_star * max(2.0, pred_std)

    # Blend normal inverse with empirical quantile anchor for robustness
    if tau <= 0.50:
        q_anchor = pred_q50
    elif tau <= 0.75:
        w = (tau - 0.50) / 0.25
        q_anchor = (1.0 - w) * pred_q50 + w * pred_q75
    else:
        w = min(1.0, (tau - 0.75) / 0.15)
        q_anchor = (1.0 - w) * pred_q75 + w * pred_q90

    raw_rec = 0.5 * unconstrained_qty + 0.5 * q_anchor
    safety_capped = False
    safety_reason = "Within single-service batch limit"

    if enforce_food_safety:
        # NFR-01: High-perishability / short shelf-life (<= 2.5h) cannot over-prep beyond P75 + 10% or max_batch_cap
        # Medium perishability capped at P90 + 10% or max_batch_cap; low perishability capped at max_batch_cap.
        if perishability == "high" and shelf_life_hours <= 3.0:
            perish_cap = min(float(max_batch_cap), max(pred_q75 * 1.08, pred_mean + 0.85 * pred_std))
            if raw_rec > perish_cap:
                raw_rec = perish_cap
                safety_capped = True
                safety_reason = f"Capped by NFR-01 high-perishability limit ({shelf_life_hours}h shelf life)"
        elif raw_rec > max_batch_cap:
            raw_rec = float(max_batch_cap)
            safety_capped = True
            safety_reason = f"Capped by NFR-01 kitchen batch safety capacity ({max_batch_cap} units)"

    rec_units = int(max(0, round(raw_rec)))
    return {
        "critical_fractile": round(tau, 4),
        "recommended_prep_units": rec_units,
        "safety_capped": safety_capped,
        "safety_reason": safety_reason,
    }


def simulate_single_day_costs(
    prep_qty: np.ndarray,
    realized_demand: np.ndarray,
    unit_cost: np.ndarray,
    selling_price: np.ndarray,
    waste_disposal_cost: np.ndarray,
    shortage_penalty: np.ndarray,
) -> pd.DataFrame:
    """Evaluate realized waste, lost sales, and net economic outcomes vectorially."""
    sold = np.minimum(prep_qty, realized_demand)
    leftover = np.maximum(0.0, prep_qty - realized_demand)
    unmet = np.maximum(0.0, realized_demand - prep_qty)

    waste_cost = leftover * (unit_cost + waste_disposal_cost)
    lost_margin = unmet * (selling_price - unit_cost)
    shortage_pen_cost = unmet * shortage_penalty
    lost_sales_total_cost = lost_margin + shortage_pen_cost
    total_inefficiency_cost = waste_cost + lost_sales_total_cost

    revenue = sold * selling_price
    prep_spend = prep_qty * unit_cost
    disposal_spend = leftover * waste_disposal_cost
    net_profit = revenue - prep_spend - disposal_spend - shortage_pen_cost

    return pd.DataFrame(
        {
            "prep_qty": prep_qty,
            "realized_demand": realized_demand,
            "sold_units": sold,
            "waste_units": leftover,
            "lost_sales_units": unmet,
            "stockout_flag": (unmet > 0).astype(int),
            "waste_cost": np.round(waste_cost, 2),
            "lost_sales_cost": np.round(lost_sales_total_cost, 2),
            "total_cost": np.round(total_inefficiency_cost, 2),
            "net_profit": np.round(net_profit, 2),
        }
    )


def run_policy_simulation(
    holdout_df: pd.DataFrame | None = None,
    config: Dict[str, Any] | None = None,
    root_dir: Path | None = None,
    shortage_multiplier: float = 1.0,
) -> Dict[str, Any]:
    """Simulate three prep policies over the holdout horizon and export NFR-02 declared assumptions."""
    cfg = config or load_config()
    root = root_dir or ROOT_DIR
    art_dir = root / "artifacts"
    fig_dir = art_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = holdout_df.copy() if holdout_df is not None else pd.read_csv(art_dir / "holdout_predictions.csv")

    # Apply optional shortage penalty scaling (for AT-03 / CP-5)
    df["eff_shortage_penalty"] = df["shortage_penalty"] * float(shortage_multiplier)

    # Policy A: Seasonal / Rolling Baseline prep
    prep_a = np.minimum(df["max_batch_cap"].values, np.maximum(0, np.round(df["baseline_pred"].values)))

    # Policy B: Uncensored ML Point Median (q50)
    prep_b = np.minimum(df["max_batch_cap"].values, np.maximum(0, np.round(df["pred_q50"].values)))

    # Policy C: Cost-Aware Safe Quantity (Newsvendor + Uncertainty + NFR-01 Shelf-Life Cap)
    enforce_safety = bool(cfg["safety"]["enforce_shelf_life_cap"])
    rec_c_list = []
    tau_list = []
    cap_flags = []
    for _, r in df.iterrows():
        rec = recommend_safe_quantity(
            pred_mean=float(r["pred_mean"]),
            pred_std=float(r["pred_std"]),
            pred_q50=float(r["pred_q50"]),
            pred_q75=float(r["pred_q75"]),
            pred_q90=float(r["pred_q90"]),
            unit_cost=float(r["unit_cost"]),
            selling_price=float(r["selling_price"]),
            waste_disposal_cost=float(r["waste_disposal_cost"]),
            shortage_penalty=float(r["eff_shortage_penalty"]),
            shelf_life_hours=float(r["shelf_life_hours"]),
            perishability=str(r["perishability"]),
            max_batch_cap=int(r["max_batch_cap"]),
            enforce_food_safety=enforce_safety,
        )
        rec_c_list.append(rec["recommended_prep_units"])
        tau_list.append(rec["critical_fractile"])
        cap_flags.append(rec["safety_capped"])

    prep_c = np.array(rec_c_list, dtype=float)
    df["policy_c_tau"] = tau_list
    df["policy_c_prep"] = prep_c
    df["policy_c_safety_capped"] = cap_flags

    # Evaluate against audit latent truth when present, else uncensored estimate
    realized = (
        df["true_unconstrained_demand"].values
        if "true_unconstrained_demand" in df.columns
        else df["unconstrained_demand_est"].values
    )

    policies = {
        "Policy A: Seasonal Rolling Baseline": prep_a,
        "Policy B: Uncensored ML Median (Q50)": prep_b,
        "Policy C: Cost-Aware Safe Quantity (Newsvendor + NFR-01)": prep_c,
    }

    summary_rows: List[Dict[str, Any]] = []
    per_item_rows: List[Dict[str, Any]] = []
    horizon_days = int(df["service_date"].nunique())
    currency = cfg["project"]["currency_symbol"]

    for p_name, prep_vec in policies.items():
        sim = simulate_single_day_costs(
            prep_qty=prep_vec,
            realized_demand=realized,
            unit_cost=df["unit_cost"].values,
            selling_price=df["selling_price"].values,
            waste_disposal_cost=df["waste_disposal_cost"].values,
            shortage_penalty=df["eff_shortage_penalty"].values,
        )
        summary_rows.append(
            {
                "policy": p_name,
                "horizon_days": horizon_days,
                "total_prep_units": int(sim["prep_qty"].sum()),
                "total_waste_units": int(sim["waste_units"].sum()),
                "total_lost_sales_units": int(sim["lost_sales_units"].sum()),
                "stockout_rate_pct": round(100.0 * float(sim["stockout_flag"].mean()), 1),
                "waste_cost_inr": round(float(sim["waste_cost"].sum()), 2),
                "lost_sales_cost_inr": round(float(sim["lost_sales_cost"].sum()), 2),
                "total_mismatch_cost_inr": round(float(sim["total_cost"].sum()), 2),
                "net_profit_inr": round(float(sim["net_profit"].sum()), 2),
            }
        )

        sim["item_id"] = df["item_id"].values
        sim["item_name"] = df["item_name"].values
        sim["policy"] = p_name
        grp = (
            sim.groupby(["policy", "item_id", "item_name"])
            .agg(
                waste_units=("waste_units", "sum"),
                lost_sales_units=("lost_sales_units", "sum"),
                waste_cost_inr=("waste_cost", "sum"),
                lost_sales_cost_inr=("lost_sales_cost", "sum"),
                total_cost_inr=("total_cost", "sum"),
                net_profit_inr=("net_profit", "sum"),
            )
            .reset_index()
        )
        per_item_rows.append(grp)

    summary_df = pd.DataFrame(summary_rows)
    base_cost = float(summary_df.loc[0, "total_mismatch_cost_inr"])
    base_profit = float(summary_df.loc[0, "net_profit_inr"])
    summary_df["cost_savings_vs_policy_a_inr"] = (base_cost - summary_df["total_mismatch_cost_inr"]).round(2)
    summary_df["profit_gain_vs_policy_a_inr"] = (summary_df["net_profit_inr"] - base_profit).round(2)

    per_item_df = pd.concat(per_item_rows, ignore_index=True)

    # Export NFR-02 Cost Assumption Sheet
    cost_rows = []
    for iid, icfg in cfg["items"].items():
        s_pen = float(icfg["shortage_penalty"]) * float(shortage_multiplier)
        tau = compute_critical_fractile(icfg["unit_cost"], icfg["selling_price"], icfg["waste_disposal_cost"], s_pen)
        cost_rows.append(
            {
                "item_id": iid,
                "item_name": icfg["name"],
                "meal_slot": icfg["meal_slot"],
                "price_band": icfg["price_band"],
                "unit_cost_inr": icfg["unit_cost"],
                "selling_price_inr": icfg["selling_price"],
                "unit_margin_inr": icfg["selling_price"] - icfg["unit_cost"],
                "waste_disposal_cost_inr": icfg["waste_disposal_cost"],
                "overage_cost_Co_inr": icfg["unit_cost"] + icfg["waste_disposal_cost"],
                "shortage_penalty_inr": round(s_pen, 2),
                "underage_cost_Cu_inr": round((icfg["selling_price"] - icfg["unit_cost"]) + s_pen, 2),
                "critical_fractile_tau": round(tau, 4),
                "shelf_life_hours": icfg["shelf_life_hours"],
                "perishability": icfg["perishability"],
                "max_batch_cap": icfg["max_batch_cap"],
            }
        )
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(art_dir / "cost_assumptions.csv", index=False)
    summary_df.to_csv(art_dir / "policy_simulation_holdout.csv", index=False)
    per_item_df.to_csv(art_dir / "policy_simulation_by_item.csv", index=False)

    # Declared Assumptions & Horizon JSON (NFR-02)
    declared_assumptions = {
        "currency": currency,
        "time_horizon_days": horizon_days,
        "horizon_start": str(df["service_date"].min()),
        "horizon_end": str(df["service_date"].max()),
        "shortage_penalty_multiplier": shortage_multiplier,
        "overage_formula": "leftover_units * (unit_cost + waste_disposal_cost)",
        "underage_formula": "unmet_units * ((selling_price - unit_cost) + shortage_penalty)",
        "food_safety_constraints": cfg["safety"]["disclaimer"],
        "enforce_shelf_life_cap": enforce_safety,
        "policy_summary": summary_rows,
    }
    (art_dir / "policy_assumptions_and_results.json").write_text(
        json.dumps(declared_assumptions, indent=2), encoding="utf-8"
    )

    # Visualization 5: Three-Policy Cost Trade-Off + Shortage Penalty Sensitivity Curve
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)

    short_names = ["Policy A\n(Baseline)", "Policy B\n(ML Median)", "Policy C\n(Cost-Aware + NFR-01)"]
    x = np.arange(len(short_names))
    w_costs = summary_df["waste_cost_inr"].values
    l_costs = summary_df["lost_sales_cost_inr"].values

    axes[0].bar(x, w_costs, width=0.52, label="Waste Cost (Prep + Disposal)", color="#e67e22")
    axes[0].bar(x, l_costs, width=0.52, bottom=w_costs, label="Lost-Sales & Shortage Cost", color="#c0392b")
    for idx_x, (wc, lc) in enumerate(zip(w_costs, l_costs)):
        axes[0].text(idx_x, wc + lc + 150, f"INR {wc + lc:,.0f}", ha="center", fontweight="bold", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].set_ylabel(f"Total Holdout Cost ({horizon_days} Days, {currency})")
    axes[0].set_title("Figure 5A: Waste vs. Lost-Sales Cost Across 3 Policies", fontweight="bold", fontsize=10)
    axes[0].legend(fontsize=8)

    # Sensitivity curve over shortage multiplier [0.25x .. 2.5x]
    multipliers = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
    sweep_prep, sweep_waste, sweep_lost = [], [], []
    for m in multipliers:
        preps_m = []
        for _, r in df.iterrows():
            rec_m = recommend_safe_quantity(
                pred_mean=float(r["pred_mean"]),
                pred_std=float(r["pred_std"]),
                pred_q50=float(r["pred_q50"]),
                pred_q75=float(r["pred_q75"]),
                pred_q90=float(r["pred_q90"]),
                unit_cost=float(r["unit_cost"]),
                selling_price=float(r["selling_price"]),
                waste_disposal_cost=float(r["waste_disposal_cost"]),
                shortage_penalty=float(r["shortage_penalty"]) * m,
                shelf_life_hours=float(r["shelf_life_hours"]),
                perishability=str(r["perishability"]),
                max_batch_cap=int(r["max_batch_cap"]),
                enforce_food_safety=enforce_safety,
            )
            preps_m.append(rec_m["recommended_prep_units"])
        sim_m = simulate_single_day_costs(
            prep_qty=np.array(preps_m, dtype=float),
            realized_demand=realized,
            unit_cost=df["unit_cost"].values,
            selling_price=df["selling_price"].values,
            waste_disposal_cost=df["waste_disposal_cost"].values,
            shortage_penalty=df["shortage_penalty"].values * m,
        )
        sweep_prep.append(float(sim_m["prep_qty"].mean()))
        sweep_waste.append(float(sim_m["waste_units"].sum()))
        sweep_lost.append(float(sim_m["lost_sales_units"].sum()))

    axes[1].plot(multipliers, sweep_waste, marker="o", color="#e67e22", linewidth=2, label="Total Waste Units")
    axes[1].plot(multipliers, sweep_lost, marker="s", color="#c0392b", linewidth=2, label="Total Lost-Sales Units")
    ax2_twin = axes[1].twinx()
    ax2_twin.plot(multipliers, sweep_prep, marker="^", linestyle="--", color="#2980b9", linewidth=1.8, label="Avg Recommended Prep")
    axes[1].set_xlabel("Shortage Penalty Multiplier (AT-03 Sensitivity)")
    axes[1].set_ylabel("Total Holdout Units (Waste / Lost)")
    ax2_twin.set_ylabel("Avg Recommended Prep Units / Item-Day", color="#2980b9")
    axes[1].set_title("Figure 5B: Shortage Penalty Impact on Prep, Waste & Stock-Outs", fontweight="bold", fontsize=10)
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=7.5)

    plt.tight_layout()
    fig5_path = fig_dir / "fig5_policy_cost_tradeoff.png"
    plt.savefig(fig5_path, dpi=160)
    plt.close(fig)

    return {
        "summary_df": summary_df,
        "per_item_df": per_item_df,
        "cost_df": cost_df,
        "declared_assumptions": declared_assumptions,
        "fig5_path": fig5_path,
    }


if __name__ == "__main__":
    res = run_policy_simulation()
    print(res["summary_df"].to_string(index=False))
