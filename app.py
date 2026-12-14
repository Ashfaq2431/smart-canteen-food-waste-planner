"""Manager-Facing Decision Support Dashboard for ML-05 Smart Canteen Food Waste Planner (T6)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from cli import _load_overrides, predict_next_service, save_manager_override
from src.acceptance_tests import run_acceptance_tests
from src.config_loader import ROOT_DIR, load_config
from src.pipeline import run_full_pipeline
from src.policies import run_policy_simulation
from src.reconcile_and_clean import load_manual_closures, run_reconciliation_and_cleaning, save_manual_closure_override


st.set_page_config(
    page_title="ML-05 Smart Canteen Food Waste Planner",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

cfg = load_config(ROOT_DIR / "config" / "project_config.yaml")
art_dir = ROOT_DIR / "artifacts"
proc_dir = ROOT_DIR / "data" / "processed"
model_meta_path = ROOT_DIR / "models" / "model_metadata.json"
model_file_path = ROOT_DIR / "models" / "demand_forecaster_v1.joblib"

if not model_file_path.exists() or not (proc_dir / "canteen_cleaned.csv").exists():
    with st.spinner("Initializing ML-05 data pipeline and training models..."):
        run_full_pipeline(regenerate_raw=False, root_dir=ROOT_DIR)

# Header & Food-Safety Disclaimer (NFR-01)
st.title("Smart Canteen Food Waste Planner (ML-05)")
st.caption(
    f"Model Version: `{cfg['project']['model_version']}` | "
    f"Team/Student: `{cfg['project']['team_id']}` | "
    f"Variant: `{cfg['project']['data_variant']}`"
)
st.warning(f"**Food-Safety Guardrail (NFR-01):** {cfg['safety']['disclaimer']}")

# Sidebar Controls (CP-5 Live Perishability & Shortage Penalty Controls)
with st.sidebar:
    st.header("Decision & Cost Controls (CP-5)")
    shortage_mult = st.slider(
        "Shortage Penalty Multiplier (AT-03)",
        min_value=0.25,
        max_value=2.50,
        value=1.00,
        step=0.25,
        help="Scales per-item shortage goodwill penalty to test waste vs stock-out trade-offs.",
    )
    enforce_safety = st.checkbox(
        "Enforce Shelf-Life & Batch Safety Caps (NFR-01)",
        value=True,
        help="Prevents optimizing cost by over-preparing short shelf-life items beyond safe batch limits.",
    )
    if model_meta_path.exists():
        meta = json.loads(model_meta_path.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("Saved Model Metadata")
        st.write(f"**Trained:** `{meta['trained_at']}`")
        st.write(f"**Train/Val/Holdout:** `{meta['split']['train_rows']}` / `{meta['split']['val_rows']}` / `{meta['split']['holdout_rows']}` rows")
        st.write(f"**Holdout WAPE:** `{meta['champion_metrics']['holdout_wape_est_pct']}%`")
        st.write(f"**Conformal 80% Margin:** `+/- {meta['conformal_margin_80']} units`")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Next-Service Prep & Override (FR-05)",
        "2. Three-Policy Cost Simulator (FR-04)",
        "3. Ledger Reconciliation & Closures (FR-01 / NFR-03)",
        "4. Model Errors & Acceptance Tests (T5 / AT-01..03)",
    ]
)

# ------------------------------------------------------------------
# TAB 1: Next-Service Prep Planner + Manager Override (FR-05, AT-02)
# ------------------------------------------------------------------
with tab1:
    st.subheader("Next-Service Demand Forecast, Uncertainty Intervals & Safe Prep Advice")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        service_dt = st.date_input("Service Date", value=date(2026, 10, 5))
    with c2:
        meal_slot = st.selectbox("Meal Slot", ["all", "lunch", "evening_snack"])
    with c3:
        event_flag = st.selectbox("Planned Campus Event (AT-02)", [0, 1], format_func=lambda x: "Event Active (1)" if x == 1 else "No Event / Cancelled (0)")
    with c4:
        exam_flag = st.selectbox("Exam Schedule", [0, 1], format_func=lambda x: "Exam Day (1)" if x == 1 else "Normal Day (0)")
    with c5:
        weather = st.selectbox("Weather Forecast", ["sunny", "cloudy", "rainy"])

    try:
        pred_df = predict_next_service(
            service_date=service_dt.isoformat(),
            meal_slot=meal_slot,
            event_flag=event_flag,
            exam_flag=exam_flag,
            weather=weather,
            shortage_multiplier=shortage_mult,
            enforce_food_safety=enforce_safety,
            root=ROOT_DIR,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Recommended Prep", f"{int(pred_df['recommended_prep_units'].sum())} units")
        m2.metric("Expected Uncensored Demand", f"{pred_df['pred_mean'].sum():.0f} units")
        m3.metric("Mean Critical Fractile (tau*)", f"{pred_df['critical_fractile'].mean():.3f}")
        m4.metric("Safety-Capped Items (NFR-01)", f"{int(pred_df['safety_capped'].sum())} / {len(pred_df)}")

        display_cols = [
            "item_id",
            "item_name",
            "meal_slot",
            "perishability",
            "shelf_life_hours",
            "pred_mean",
            "pred_q10",
            "pred_q50",
            "pred_q90",
            "pred_std",
            "critical_fractile",
            "recommended_prep_units",
            "safety_capped",
            "safety_note",
        ]
        st.dataframe(pred_df[display_cols], width="stretch", hide_index=True)

        # Uncertainty bar/interval chart
        chart = (
            alt.Chart(pred_df)
            .mark_bar(opacity=0.35, color="#3498db")
            .encode(
                x=alt.X("item_name:N", title="Menu Item"),
                y=alt.Y("pred_q10:Q", title="Units (P10-P90 Interval & Safe Prep)"),
                y2="pred_q90:Q",
                tooltip=["item_name", "pred_q10", "pred_mean", "pred_q90", "recommended_prep_units"],
            )
        )
        pts = (
            alt.Chart(pred_df)
            .mark_point(filled=True, size=120, color="#c0392b")
            .encode(
                x="item_name:N",
                y="recommended_prep_units:Q",
                tooltip=["item_name", "recommended_prep_units", "critical_fractile"],
            )
        )
        st.altair_chart((chart + pts).properties(height=310), use_container_width=True)

        # Manager Override Form (FR-05)
        st.markdown("### Manager Override Log (FR-05)")
        with st.form("manager_override_form"):
            oc1, oc2, oc3 = st.columns([1.4, 1, 2.2])
            with oc1:
                ov_item = st.selectbox("Item to Override", pred_df["item_id"].tolist())
            row_match = pred_df[pred_df["item_id"] == ov_item].iloc[0]
            with oc2:
                ov_units = st.number_input(
                    f"Override Qty (Max Cap: {int(row_match['max_batch_cap'])})",
                    min_value=0,
                    max_value=int(row_match["max_batch_cap"]),
                    value=int(row_match["recommended_prep_units"]),
                )
            with oc3:
                ov_reason = st.text_input("Manager Reason", value="Local club announcement / kitchen staffing adjustment")
            submitted = st.form_submit_button("Save Manager Override")
            if submitted:
                save_manager_override(
                    service_date=service_dt.isoformat(),
                    meal_slot=str(row_match["meal_slot"]),
                    item_id=ov_item,
                    recommended_units=int(row_match["recommended_prep_units"]),
                    override_units=int(ov_units),
                    reason=ov_reason,
                    root=ROOT_DIR,
                )
                st.success(f"Override saved for {ov_item}: {int(row_match['recommended_prep_units'])} -> {int(ov_units)} units.")

        ov_hist = _load_overrides(ROOT_DIR)
        if len(ov_hist) > 0:
            st.caption("Recent Manager Overrides")
            st.dataframe(ov_hist.tail(8), width="stretch", hide_index=True)
    except Exception as exc:
        st.error(f"Unable to generate prediction: {exc}")

# ------------------------------------------------------------------
# TAB 2: Three-Policy Cost Simulator (FR-04, NFR-02)
# ------------------------------------------------------------------
with tab2:
    st.subheader("Three-Policy Cost Simulation & Declared Assumptions (FR-04 / NFR-02)")
    sim_res = run_policy_simulation(config=cfg, root_dir=ROOT_DIR, shortage_multiplier=shortage_mult)
    assump = sim_res["declared_assumptions"]
    st.info(
        f"**Declared Time Horizon:** `{assump['horizon_start']}` to `{assump['horizon_end']}` "
        f"({assump['time_horizon_days']} holdout days) | **Currency:** `{assump['currency']}` | "
        f"**Shortage Multiplier:** `{shortage_mult:.2f}x` | "
        f"**Waste Formula:** `{assump['overage_formula']}` | "
        f"**Lost-Sales Formula:** `{assump['underage_formula']}`"
    )
    st.dataframe(sim_res["summary_df"], width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Per-Item Policy Breakdown")
        st.dataframe(sim_res["per_item_df"], width="stretch", hide_index=True)
    with col_b:
        st.markdown("#### Unit Cost, Shortage Penalty & Shelf-Life Matrix (NFR-02)")
        st.dataframe(sim_res["cost_df"], width="stretch", hide_index=True)

# ------------------------------------------------------------------
# TAB 3: Inventory Reconciliation & Manual Closure Corrections (FR-01, NFR-03)
# ------------------------------------------------------------------
with tab3:
    st.subheader("Inventory Reconciliation Ledger & Stock-Out Censoring (FR-01 / FR-03 / NFR-03)")
    ledger_path = art_dir / "reconciled_ledger.csv"
    if ledger_path.exists():
        ledger_df = pd.read_csv(ledger_path)
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Total Ledger Rows", len(ledger_df))
        rc2.metric("Audit Mismatches (FR-01)", int((ledger_df["reconciliation_status"] == "MISMATCH_AUDIT_REQUIRED").sum()))
        rc3.metric("Censored Stock-Out Rows", int(ledger_df["is_censored"].sum()))
        rc4.metric("Closure Rows (NFR-03)", int(ledger_df["is_closure_day"].sum()))

        status_filter = st.multiselect(
            "Filter by Reconciliation Status",
            options=sorted(ledger_df["reconciliation_status"].unique().tolist()),
            default=["MISMATCH_AUDIT_REQUIRED", "RECONCILED_WITH_DISPOSAL", "CLOSED_DAY_ZERO"],
        )
        filtered = ledger_df[ledger_df["reconciliation_status"].isin(status_filter)] if status_filter else ledger_df
        st.dataframe(filtered, width="stretch", hide_index=True)

    st.markdown("### Manual Unusual Closure Correction (NFR-03)")
    closures = load_manual_closures(cfg, ROOT_DIR)
    st.write("Active Closure Days:", closures)
    with st.form("closure_form"):
        cl1, cl2, cl3 = st.columns([1, 2.5, 1])
        with cl1:
            cl_date = st.date_input("Closure Date", value=date(2026, 9, 4))
        with cl2:
            cl_reason = st.text_input("Closure Reason", value="Unplanned kitchen maintenance closure")
        with cl3:
            cl_state = st.selectbox("Action", ["Mark Closed", "Mark Open"])
        if st.form_submit_button("Apply Closure Override"):
            save_manual_closure_override(
                service_date=cl_date.isoformat(),
                reason=cl_reason,
                is_closed=(cl_state == "Mark Closed"),
                root=ROOT_DIR,
            )
            run_reconciliation_and_cleaning(config=cfg, root_dir=ROOT_DIR)
            st.success(f"Updated closure status for {cl_date.isoformat()} and re-ran ledger reconciliation.")

# ------------------------------------------------------------------
# TAB 4: Model Results, Errors, Surprising Day & Acceptance Tests
# ------------------------------------------------------------------
with tab4:
    st.subheader("Model Comparison, Holdout Error Inspection & Acceptance Tests (T4 / T5)")
    res_path = art_dir / "results_table.csv"
    err_path = art_dir / "holdout_errors.csv"
    if res_path.exists():
        st.markdown("#### Baseline vs. Candidate Models (Chronological Holdout)")
        st.dataframe(pd.read_csv(res_path), width="stretch", hide_index=True)

    if err_path.exists():
        st.markdown("#### Top Holdout Error Cases (Including Surprising Demand Day 2026-09-18)")
        st.dataframe(pd.read_csv(err_path).head(12), width="stretch", hide_index=True)

    st.markdown("#### Live Acceptance Test Suite (AT-01, AT-02, AT-03)")
    if st.button("Run Acceptance Tests Now"):
        at_report = run_acceptance_tests(config=cfg, root_dir=ROOT_DIR)
    elif (art_dir / "acceptance_tests_evidence.json").exists():
        at_report = json.loads((art_dir / "acceptance_tests_evidence.json").read_text(encoding="utf-8"))
    else:
        at_report = None

    if at_report:
        st.success(f"All Acceptance Tests Passed: `{at_report['all_passed']}` (Executed: `{at_report['executed_at']}`)")
        for t in at_report["tests"]:
            with st.expander(f"{t['test_id']}: {t['title']} — {'PASS' if t['passed'] else 'FAIL'}", expanded=True):
                st.write(t["conclusion"])
                st.json(t["evidence"])
