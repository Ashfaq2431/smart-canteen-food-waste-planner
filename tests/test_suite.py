"""Comprehensive pytest suite for ML-05 Smart Canteen Food Waste Planner."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from cli import main as cli_main, predict_next_service, save_manager_override
from src.acceptance_tests import run_acceptance_tests
from src.config_loader import ROOT_DIR, load_config
from src.features import build_feature_table
from src.policies import compute_critical_fractile, recommend_safe_quantity, run_policy_simulation
from src.reconcile_and_clean import run_reconciliation_and_cleaning


def test_fr01_inventory_reconciliation():
    res = run_reconciliation_and_cleaning()
    df = res["cleaned_df"]
    counts = res["summary"]["reconciliation_counts"]
    assert counts.get("RECONCILED_OK", 0) > 300
    assert counts.get("MISMATCH_AUDIT_REQUIRED", 0) == 2
    assert counts.get("RECONCILED_WITH_DISPOSAL", 0) >= 1
    mismatch_rows = df[df["reconciliation_status"] == "MISMATCH_AUDIT_REQUIRED"]
    assert (mismatch_rows["reconciliation_diff"] != 0).all()


def test_nfr03_closure_days_handled():
    df = pd.read_csv(ROOT_DIR / "data" / "processed" / "canteen_cleaned.csv")
    closed = df[df["is_closure_day"]]
    assert len(closed) == 12  # 2 closure days x 6 items
    assert set(closed["service_date"].unique()) == {"2026-08-15", "2026-09-04"}
    assert (closed["units_prepared"] == 0).all()


def test_fr03_censoring_and_uncensoring():
    df = pd.read_csv(ROOT_DIR / "data" / "processed" / "canteen_cleaned.csv")
    open_cens = df[(~df["is_closure_day"]) & (df["is_censored"] == 1)]
    assert len(open_cens) > 50
    assert (open_cens["unconstrained_demand_est"] > open_cens["units_sold"]).all()
    open_unc = df[(~df["is_closure_day"]) & (df["is_censored"] == 0)]
    assert np.allclose(open_unc["unconstrained_demand_est"], open_unc["units_sold"])


def test_t3_zero_future_target_leakage():
    df = pd.read_csv(ROOT_DIR / "data" / "processed" / "canteen_cleaned.csv")
    feat = build_feature_table(df)
    item1 = feat[feat["item_id"] == "ITEM-01"].sort_values("service_date").reset_index(drop=True)
    # Row 5's lag_1_uncensored must exactly equal row 4's unconstrained_demand_est
    assert pytest.approx(item1.loc[5, "lag_1_uncensored"], rel=1e-6) == item1.loc[4, "unconstrained_demand_est"]
    # Row 8's rolling_7_mean_uncensored must equal mean of rows 1..7
    expected_r7 = item1.loc[1:7, "unconstrained_demand_est"].mean()
    assert pytest.approx(item1.loc[8, "rolling_7_mean_uncensored"], rel=1e-6) == expected_r7


def test_fr02_fr05_model_bundle_and_monotonic_quantiles():
    bundle = joblib.load(ROOT_DIR / "models" / "demand_forecaster_v1.joblib")
    df = pd.read_csv(ROOT_DIR / "data" / "processed" / "canteen_cleaned.csv")
    feat = build_feature_table(df).tail(12)
    preds = bundle.predict_with_uncertainty(feat)
    assert (preds["pred_q10"] <= preds["pred_q25"]).all()
    assert (preds["pred_q25"] <= preds["pred_q50"]).all()
    assert (preds["pred_q50"] <= preds["pred_q75"]).all()
    assert (preds["pred_q75"] <= preds["pred_q90"]).all()
    assert (preds["pred_std"] > 0).all()


def test_nfr01_food_safety_perishability_cap():
    # Even with huge shortage penalty, high-perishability 2.0h item cannot exceed max_batch_cap
    rec = recommend_safe_quantity(
        pred_mean=145.0,
        pred_std=25.0,
        pred_q50=145.0,
        pred_q75=160.0,
        pred_q90=185.0,
        unit_cost=22.0,
        selling_price=50.0,
        waste_disposal_cost=4.0,
        shortage_penalty=200.0,
        shelf_life_hours=2.0,
        perishability="high",
        max_batch_cap=155,
        enforce_food_safety=True,
    )
    assert rec["recommended_prep_units"] <= 155
    assert rec["safety_capped"] is True


def test_fr04_nfr02_three_policy_simulation():
    sim = run_policy_simulation()
    summary = sim["summary_df"]
    assert len(summary) == 3
    assert summary.loc[2, "total_mismatch_cost_inr"] < summary.loc[0, "total_mismatch_cost_inr"]
    assert sim["declared_assumptions"]["time_horizon_days"] == 14
    assert "overage_formula" in sim["declared_assumptions"]


def test_acceptance_tests_at01_at02_at03():
    report = run_acceptance_tests()
    assert report["all_passed"] is True
    for t in report["tests"]:
        assert t["passed"] is True


def test_cli_predict_and_graceful_errors(tmp_path: Path):
    pred = predict_next_service("2026-10-05", meal_slot="lunch", event_flag=1, weather="rainy")
    assert len(pred) == 3
    assert (pred["recommended_prep_units"] > 0).all()

    # Invalid date returns exit code 1 gracefully
    rc_bad_date = cli_main(["predict", "--date", "10-05-2026"])
    assert rc_bad_date == 1

    # Exceeding max_batch_cap in override raises ValueError
    with pytest.raises(ValueError, match="NFR-01"):
        save_manager_override(
            service_date="2026-10-05",
            meal_slot="lunch",
            item_id="ITEM-01",
            recommended_units=110,
            override_units=999,
            reason="Too high",
            root=tmp_path,
        )


def test_streamlit_dashboard_renders():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=20)
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(at.tabs) == 4
    assert len(at.dataframe) >= 6

