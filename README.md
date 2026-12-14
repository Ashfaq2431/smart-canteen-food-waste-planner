# Smart Canteen Food Waste Planner (ML-05)

Demand forecasting and Newsvendor decision-analytics prototype for campus canteen meal preparation. Built strictly to the **CYBERNAUT ML-05 Software Requirements Specification (Student Edition)**.

> **Food-Safety Notice (NFR-01):** This system is a quantitative prep-planning aid only. It performs **no automated food-safety judgments**. Shelf-life and batch caps are scheduling constraints; kitchen personnel remain solely responsible for hygiene, holding temperatures, and food safety.

---

## Project Architecture & Repository Layout

```text
├── config/
│   └── project_config.yaml          # Team metadata, cost matrix, shelf-life & safety caps
├── data/
│   ├── raw/                         # Immutable raw CSVs (daily log, calendar, 2-day spot counts)
│   ├── processed/                   # Cleaned dataset, manual closure overrides, cleaning logs
│   ├── DATA_MANIFEST.md             # Source provenance, schema, SHA-256 & license statement
│   └── manifest.json
├── src/
│   ├── config_loader.py             # Config schema & unit economics validation
│   ├── data_generator.py            # Reproducible synthetic log + 2-day spot counts generator
│   ├── reconcile_and_clean.py       # FR-01 balance check, NFR-03 closures, FR-03 uncensoring
│   ├── eda.py                       # T3 validity/leakage checks + Figures 1–3
│   ├── features.py                  # Strictly causal shifted lag/rolling features
│   ├── model_bundle.py              # Serializable conformal-calibrated quantile bundle
│   ├── models.py                    # Baseline + Ridge/RF/Quantile-HGB training & holdout metrics
│   ├── policies.py                  # Newsvendor safe quantity rules, NFR-01 caps & 3-policy simulator
│   ├── acceptance_tests.py          # Automated AT-01, AT-02, AT-03 verification
│   ├── pipeline.py                  # End-to-end pipeline orchestrator
│   └── report_generator.py          # Generates docs/final_report.md, HTML & final_report.pdf
├── models/
│   ├── demand_forecaster_v1.joblib  # Saved champion model bundle (v1.0.0)
│   └── model_metadata.json
├── artifacts/
│   ├── figures/                     # Labelled EDA, forecast & policy trade-off charts (PNG)
│   ├── reconciled_ledger.csv        # FR-01 item ledger with censoring & disposal flags
│   ├── results_table.csv / .md      # Chronological holdout model comparison
│   ├── holdout_errors.csv           # Per-row holdout errors (ranked for error inspection)
│   ├── cost_assumptions.csv         # NFR-02 declared cost matrix & critical fractiles
│   ├── policy_simulation_holdout.csv# FR-04 three-policy cost & profit comparison
│   └── acceptance_tests_evidence.md # AT-01, AT-02, AT-03 verified outputs
├── docs/
│   ├── T1_problem_definition_and_traceability.md
│   ├── EXPERIMENT_JOURNAL.md
│   ├── DEMO_SCRIPT.md
│   └── final_report.md
├── tests/
│   └── test_suite.py                # Automated pytest suite (FR, NFR, AT, leakage, CLI, UI)
├── app.py                           # Manager-facing Streamlit dashboard (T6)
├── cli.py                           # Validated CLI prototype (T6)
├── final_report.pdf                 # Mandatory 8-section evidence-based report (Section 12)
├── requirements.txt
└── environment.yml
```

---

## Quick Setup

```powershell
python -m pip install -r requirements.txt
```

Or with Conda:
```powershell
conda env create -f environment.yml
conda activate smart-canteen-ml05
```

---

## Usage

### 1. Run the End-to-End Pipeline
```powershell
python -m src.pipeline
```

### 2. Launch the Manager-Facing Dashboard (Streamlit)
```powershell
streamlit run app.py
```

### 3. CLI Commands (`cli.py`)
```powershell
# Next-service forecast & safe prep quantities
python cli.py predict --date 2026-10-05 --slot all --event 1 --weather rainy

# Simulate 3 policies under custom mentor shortage penalty
python cli.py simulate --penalty-mult 1.5

# Record a manager override (FR-05)
python cli.py override --date 2026-10-05 --slot evening_snack --item ITEM-05 --recommended 157 --override-units 165 --reason "Late club registration"

# Mark an unusual closure day (NFR-03)
python cli.py closure --date 2026-09-25 --reason "Campus utility maintenance"

# Verify AT-01, AT-02, AT-03 acceptance tests
python cli.py verify
```

### 4. Run Automated Tests
```powershell
python -m pytest -v
```

---

## Mandatory Submission Checklist (SRS Section 13)

- [x] `final_report.pdf` (8 mandatory sections with embedded charts & tables)
- [x] `README.md`, `requirements.txt`, `environment.yml`
- [x] `src/`, `app.py`, `cli.py`, `tests/`
- [x] `data/DATA_MANIFEST.md`, `data/manifest.json`, immutable `data/raw/`
- [x] `artifacts/reconciled_ledger.csv`, `artifacts/results_table.csv`, `artifacts/holdout_errors.csv`, `artifacts/cost_assumptions.csv`
- [x] `artifacts/acceptance_tests_evidence.md` & `docs/DEMO_SCRIPT.md`
- [ ] `SRS.pdf`: Place the official course-issued `SRS.pdf` in the repository root alongside `final_report.pdf` prior to final zipping.
