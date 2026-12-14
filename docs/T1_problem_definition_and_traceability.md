# T1: Problem Definition, Scope & Requirement Traceability Matrix (ML-05)

## 1. One-Page Use Case Summary
- **Project Code & Title**: `ML-05` — *Smart Canteen Food Waste Planner*
- **Core Question**: *How much of each menu item should a campus canteen prepare prior to service to minimize food waste and disposal cost without causing frequent stock-outs?*
- **Decision User**: Campus Canteen Manager / Head Cook (supported by kitchen prep leads before `lunch` and `evening_snack` production batches).
- **Target & Output Definition**:
  - **Forecast Target**: Next-service *unconstrained item demand* (`units`) per `(service_date, meal_slot, item_id)` estimated after adjusting for right-censoring on stock-out days, paired with P10–P90 conformal-calibrated prediction intervals.
  - **Decision Output**: Recommended safe prep quantity (`recommended_prep_units`) derived from the Newsvendor critical fractile $\tau^* = \frac{(p - c) + s}{p + w + s}$, constrained by shelf-life and batch safety caps, plus a logged manager override field.

## 2. Scope & Exclusions (SRS Section 04 & NFR-01)
- **In Scope**:
  - Daily inventory balance reconciliation (`prepared = sold + leftover + documented_disposal`).
  - Censoring-aware demand forecasting across 6 menu items and 2 meal slots using historical lags, calendar day types (`regular`, `exam`, `event`, `weekend`), weather, and 2-day observed counter spot counts.
  - Three-policy economic simulation (Baseline vs. ML Median vs. Cost-Aware Safe Quantity) under explicit cost assumptions and time horizons.
  - Interactive manager dashboard (`app.py`) and validated CLI (`cli.py`) with manual closure day overrides (`NFR-03`).
- **Explicit Exclusions**:
  - **No automated food-safety judgments**: The software enforces configured shelf-life and batch caps as scheduling guardrails only; physical food safety, temperature checks, and discard decisions remain strictly with certified kitchen staff.
  - **No multi-day carryover optimization for high-perishability items**: High-perishability cooked meals (`Veg Paneer Thali`, `Masala Dosa`, `Masala Chai`) are treated as single-service batches.

## 3. Requirement-to-Test Traceability Matrix

| Req ID | Requirement Summary | Implementation Module(s) | Automated Verification / Test | Evidence Artifact |
|---|---|---|---|---|
| **FR-01** | Check `prepared = sold + leftover` when no other disposal is documented | `src/reconcile_and_clean.py` | `tests/test_suite.py::test_fr01_inventory_reconciliation` | `artifacts/reconciled_ledger.csv`, `data/processed/cleaning_log.md` |
| **FR-02** | Build seasonal/rolling baseline and candidate demand models | `src/models.py`, `src/features.py` | `tests/test_suite.py::test_fr02_fr05_model_bundle_and_monotonic_quantiles` | `artifacts/results_table.csv`, `models/demand_forecaster_v1.joblib` |
| **FR-03** | Estimate safe quantity rules and document stock-out censoring | `src/reconcile_and_clean.py`, `src/policies.py` | `tests/test_suite.py::test_fr03_censoring_and_uncensoring` | `artifacts/reconciled_ledger.csv`, `artifacts/figures/fig3_censoring_and_reconciliation.png` |
| **FR-04** | Simulate waste cost and lost-sales cost under three policies | `src/policies.py` | `tests/test_suite.py::test_fr04_nfr02_three_policy_simulation` | `artifacts/policy_simulation_holdout.csv`, `artifacts/figures/fig5_policy_cost_tradeoff.png` |
| **FR-05** | Present per-item uncertainty and manager override feature | `src/model_bundle.py`, `app.py`, `cli.py` | `tests/test_suite.py::test_fr02_fr05_model_bundle_and_monotonic_quantiles` | `app.py` (Tab 1), `artifacts/manager_overrides.csv` |
| **NFR-01** | Never optimize costs by ignoring food-safety or stock-life constraints | `src/policies.py`, `config/project_config.yaml`, `app.py` | `tests/test_suite.py::test_nfr01_food_safety_perishability_cap` | `artifacts/cost_assumptions.csv`, Dashboard banner |
| **NFR-02** | Every savings estimate must declare costs, assumptions, and time horizon | `src/policies.py`, `app.py` | `tests/test_suite.py::test_fr04_nfr02_three_policy_simulation` | `artifacts/policy_assumptions_and_results.json`, `artifacts/cost_assumptions.csv` |
| **NFR-03** | Allow manual correction of unusual closure days | `src/reconcile_and_clean.py`, `app.py`, `cli.py` | `tests/test_suite.py::test_nfr03_closure_days_handled` | `data/processed/cleaning_log.md`, `app.py` (Tab 3) |
| **AT-01** | Best-selling item sells out early -> no naive assumption | `src/acceptance_tests.py`, `src/models.py` | `tests/test_suite.py::test_acceptance_tests_at01_at02_at03` | `artifacts/acceptance_tests_evidence.md` |
| **AT-02** | Planned event cancelled -> prep advice responds | `src/acceptance_tests.py`, `app.py` | `tests/test_suite.py::test_acceptance_tests_at01_at02_at03` | `artifacts/acceptance_tests_evidence.md` |
| **AT-03** | Mentor changes shortage penalty -> quantity & cost trade-off | `src/acceptance_tests.py`, `src/policies.py`, `app.py` | `tests/test_suite.py::test_acceptance_tests_at01_at02_at03` | `artifacts/acceptance_tests_evidence.md`, `fig5_policy_cost_tradeoff.png` |
