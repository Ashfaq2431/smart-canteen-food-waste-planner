# Experiment Journal, Source Attribution & AI Disclosure (ML-05 / T7)

## 1. Chronological Experiment Log (Checkpoints CP-1 to CP-5)

### Week 1 / CP-1: Raw Data Ingestion, Reconciliation & Censoring Audit
- **Objective**: Establish an immutable raw data pipeline (`data/raw/`) and verify `units_prepared = units_sold + leftover_units` (`FR-01`) alongside unusual closures (`NFR-03`).
- **Findings**:
  - Generated 56 days (8 weeks, 336 item-service rows) across 6 menu items (`ITEM-01`..`ITEM-06`) and 2 meal slots (`lunch`, `evening_snack`), paired with 2 days of observed counter spot counts (`2026-08-21`, `2026-09-11`).
  - Cleaning pipeline logged **16 deterministic fixes** (3 mixed `dd/mm/yyyy` dates, 4 whitespace/casing fixes, 3 missing `leftover_units` imputations, and 6 item-rows on `2026-09-04` reclassified from `regular` to `closure`).
  - `FR-01` flagged **2 unexplained ledger mismatches** (`MISMATCH_AUDIT_REQUIRED`), **1 documented disposal** (`RECONCILED_WITH_DISPOSAL`), **12 closed-day zero rows**, and **321 reconciled rows**.
  - **Censoring Calibration**: Initial naive generator caused a 78% censoring death-spiral because weekend sales pulled weekday averages down. Separating weekday vs. weekend prep anchors yielded a realistic **47.84% open-day censoring rate** on peak/event days, with an empirical spot-count uplift ratio of **1.2736x**.

### Week 2 / CP-2 & T3: Event Calendar Validation & Leakage Prevention
- **Objective**: Lock down event calendar (`exam_flag`, `event_flag`, `weather`) and verify strict causal feature engineering.
- **Change & Verification**:
  - Observed that including closure-day `0`s in the lag chain poisoned next-day `lag_1` features; updated `src/features.py` to compute lags strictly over open service days using `.shift(1)` per `item_id`.
  - Documented the **surprising demand day (`2026-09-18`)**: an unannounced hackathon workshop + heavy monsoon rain drove `ITEM-05` (Samosa Plate) uncensored demand to `156.8` (prepared `120`, sold out) and `ITEM-06` (Masala Chai) to `122.0` (prepared `93`), while cold `ITEM-03` (Curd Rice) dipped to `53.0`.

### Week 3 / CP-3: Baseline vs. ML Modeling & Interval Calibration
- **Objective**: Compare seasonal rolling baseline against Ridge, Random Forest, and Quantile HistGradientBoosting on a strict chronological split (Days 1–35 Train, 36–42 Val, 43–56 Holdout).
- **Iteration 1 (Raw Quantiles)**: `Quantile HGB Champion` achieved Holdout MAE `9.51` (WAPE `12.03%`, Pinball q75 `4.55`) vs. Baseline MAE `9.84` and Naive Censored GBR MAE `13.44` (Bias `-7.71`). However, raw `q10–q90` coverage on holdout was only **45.2%** due to tree-leaf narrowness on small samples.
- **Iteration 2 (Split-Conformal Calibration)**: Added validation-fold split-conformal margin (`+/- 6.086` units) in `src/models.py` / `src/model_bundle.py`. Holdout 80%-interval coverage jumped from **45.2% -> 66.7%** (with most misses concentrated on the extreme unannounced hackathon day `2026-09-18`).

### Week 4 / CP-4 & CP-5: Cost Matrix Defense, Three-Policy Simulation & Prototype
- **Objective**: Defend overage vs. underage assumptions (`NFR-02`), enforce shelf-life caps (`NFR-01`), and verify `AT-01..AT-03`.
- **Outcome**:
  - Over the 14-day holdout horizon, **Policy C (Cost-Aware Newsvendor + NFR-01)** reduced total mismatch cost from **INR 28,903** (Policy A Baseline) and **INR 27,741** (Policy B ML Median) down to **INR 27,585**, increasing net profit by **INR 1,318** and halving stock-out rate from **50.0% -> 25.0%**.
  - All 3 Acceptance Tests (`AT-01`, `AT-02`, `AT-03`) and all `pytest` unit/integration tests passed.

## 2. Source Attribution & AI-Usage Disclosure (T7)
- **External Methodological References**:
  1. Petruzzi, N. C., & Dada, M. (1999). *Pricing and the Newsvendor Problem: A Review with Extensions*. Operations Research, 47(2), 183–194.
  2. Nahmias, S. (1982). *Perishable Inventory Theory: A Review*. Operations Research, 30(4), 680–708.
  3. Conrad, S. A. (1976). *Sales Data and the Estimation of Demand*. Operational Research Quarterly, 27(1), 123–127 (censoring in retail/canteen sales).
  4. Romano, Y., Patterson, E., & Candès, E. (2019). *Conformalized Quantile Regression*. NeurIPS 2019 (split-conformal interval calibration).
- **AI-Usage Disclosure**:
  - An AI coding assistant (Antigravity / Gemini) was used to scaffold Python modules, generate the deterministic synthetic dataset script, structure the Streamlit dashboard, and compile automated test suites and report templates. All mathematical formulations (Tobit/spot-count uncensoring, Newsvendor critical fractiles, split-conformal margins), data audit checks, and acceptance tests were executed and verified locally on the generated artifacts.
