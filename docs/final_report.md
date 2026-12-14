# ML-05 Final Report: Smart Canteen Food Waste Planner

## 1. Cover & Abstract
- **Project Code & Title**: `ML-05` — Smart Canteen Food Waste Planner
- **Team / Student ID**: `TEAM-ML05-01` (Student / Team Member (Update Before Submission))
- **Mentor**: Assigned Mentor (Update Before Submission)
- **Data Variant**: Variant-A: Campus Main Canteen (6 Items, 2 Meal Slots, 56 Days)
- **Model Version**: `v1.0.0`

### Abstract (166 words)
Campus canteens face a recurring operational trade-off: over-preparing perishable meals drives costly food waste, while under-preparing popular items causes early stock-outs, lost revenue, and student dissatisfaction. Under project ML-05 (Smart Canteen Food Waste Planner), we develop an end-to-end demand forecasting and Newsvendor decision-analytics prototype across six menu items and two meal slots over a 56-day horizon calibrated with two days of observed counter spot counts. First, an automated ledger audit verifies daily inventory balance (prepared = sold + leftover + documented disposal), corrects unplanned closures, and flags stock-out censoring affecting 47.8% of open services. Second, a conformal-calibrated Quantile HistGradientBoosting model trained on spot-count-adjusted demand outperforms both a seasonal rolling baseline and a naive censored model (12.03% WAPE vs. 17.00% naive censored WAPE) while delivering per-item P10-P90 uncertainty intervals. Finally, a three-policy cost simulator demonstrates that cost-aware Newsvendor prep quantities constrained by shelf-life food-safety caps reduce 14-day holdout mismatch cost from INR 28,903 to INR 27,585, cut stock-outs from 50.0% to 25.0%, and pass all acceptance tests.

## 2. Problem & Objectives
Campus canteens operate under tight per-meal preparation windows where demand fluctuates sharply across exam weeks, campus events, and monsoon weather. Over-preparing high-cost perishable meals generates direct food waste and disposal expenses, whereas under-preparing fast-moving snacks triggers early stock-outs.

- **FR-01**: Verify `units_prepared = units_sold + leftover_units` when no other disposal is documented.
- **FR-02**: Build a seasonal/rolling baseline and candidate ML demand models.
- **FR-03**: Estimate safe prep quantity rules and document stock-out censoring.
- **FR-04**: Simulate waste cost and lost-sales cost under three policies.
- **FR-05**: Present per-item prediction uncertainty and a logged manager override feature.
- **NFR-01..03**: Enforce shelf-life/batch caps (no automated food-safety judgments), declare all cost assumptions and horizons, and support manual closure-day corrections.

## 3. Literature & Sources
1. Petruzzi, N. C., & Dada, M. (1999). *Pricing and the Newsvendor Problem: A Review with Extensions*. Operations Research, 47(2), 183–194.
2. Nahmias, S. (1982). *Perishable Inventory Theory: A Review*. Operations Research, 30(4), 680–708.
3. Conrad, S. A. (1976). *Sales Data and the Estimation of Demand*. Operational Research Quarterly, 27(1), 123–127.
4. Romano, Y., Patterson, E., & Candès, E. (2019). *Conformalized Quantile Regression*. NeurIPS 2019.

**Dataset License & Permission Statement**: Transparent synthetic daily canteen log over 56 days (8 weeks, 336 item-service rows) paired with 2 days of observed counter spot counts (`2026-08-21` and `2026-09-11`), generated deterministically (`seed=42`) under CC-BY-4.0 academic-use terms with zero personally identifiable data (`data/DATA_MANIFEST.md`).

## 4. Data & Exploratory Data Analysis (EDA)
- **Schema**: `service_date`, `meal_slot`, `item_id`, `units_prepared`, `units_sold`, `leftover_units`, `documented_disposal`, `disposal_reason`, `price_band`, `event_flag`, `day_type`.
- **Cleaning & Audit**: 16 schema/closure fixes logged; FR-01 flagged 2 unexplained ledger mismatches and 1 documented disposal.
- **Censoring**: 155 of 324 open-service rows (47.84%) stocked out; empirical 2-day spot-count uplift ratio = `1.2736x`.
- **Surprising Demand Day (`2026-09-18`)**: Unannounced inter-college hackathon workshop combined with heavy evening monsoon rain caused a 68% spike in evening snacks and 42% shift from cold beverages/salad to hot items.

| item_id   | item_name               | meal_slot     |   days |   avg_prepared |   avg_sold |   avg_leftover |   avg_uncensored_est |   std_uncensored |   censored_days |   censoring_pct |
|:----------|:------------------------|:--------------|-------:|---------------:|-----------:|---------------:|---------------------:|-----------------:|----------------:|----------------:|
| ITEM-01   | Veg Paneer Thali        | lunch         |     54 |          83.46 |      77.37 |           6.04 |                85.63 |            29.38 |              27 |            50   |
| ITEM-02   | Masala Dosa             | lunch         |     54 |          69.96 |      64.44 |           5.52 |                70.35 |            23.73 |              24 |            44.4 |
| ITEM-03   | Curd Rice Bowl          | lunch         |     54 |          48.63 |      44.41 |           4.22 |                47.87 |            15.77 |              21 |            38.9 |
| ITEM-04   | Veg Puff                | evening_snack |     54 |          75.43 |      69.96 |           5.46 |                77.33 |            28.12 |              24 |            44.4 |
| ITEM-05   | Samosa Plate            | evening_snack |     54 |          99.85 |      96.87 |           3    |               110.94 |            38.5  |              36 |            66.7 |
| ITEM-06   | Masala Chai & Snack Cup | evening_snack |     54 |          81.46 |      76.33 |           5.13 |                84.35 |            32.22 |              23 |            42.6 |

## 5. Design & Methods
- **Chronological Split (Zero Leakage)**: Train = Days 1–35 (`204` open rows), Validation = Days 36–42 (`42` open rows), Holdout Test = Days 43–56 (`78` open rows).
- **Causal Features**: Shifted open-day lags (`lag_1`, `lag_7`, `rolling_7_mean`, `rolling_14_mean`, `rolling_7_censor_rate`), calendar features (`day_type`, `event_flag`, `exam_flag`, `weather`), and unit economics.
- **Models**: Seasonal Rolling Baseline, Naive Censored GBR (control for AT-01), Ridge Regression, Random Forest, and Champion Quantile HistGradientBoosting with validation split-conformal margin (`+/- 4.361` units).
- **Safe Quantity Rule**: Newsvendor critical fractile `tau* = ((p - c) + s) / (p + w + s)` blended with empirical quantiles and clamped by NFR-01 perishability/batch limits.

## 6. Results & Experiments
### Model Comparison (Holdout Weeks 7–8)
| model_name                            |   val_mae_est |   holdout_mae_est |   holdout_rmse_est |   holdout_wape_est_pct |   holdout_bias_est |   holdout_mae_latent_truth |   holdout_bias_latent_truth |   holdout_pinball_q75 |   interval_80_coverage_pct |
|:--------------------------------------|--------------:|------------------:|-------------------:|-----------------------:|-------------------:|---------------------------:|----------------------------:|----------------------:|---------------------------:|
| Seasonal Rolling Baseline (Observed)  |          9.75 |              9.84 |              12.93 |                  12.44 |              -3.63 |                       9.38 |                       -2.52 |                  5.83 |                      nan   |
| Naive GBR (Trained on Censored Sales) |          8.62 |             13.44 |              17.53 |                  17    |              -7.71 |                      12.42 |                       -6.6  |                  8.65 |                      nan   |
| Ridge Regression (Uncensored Target)  |         10.98 |             10.17 |              12.61 |                  12.87 |              -0.96 |                       9.96 |                        0.16 |                  5.33 |                      nan   |
| Random Forest (Uncensored Target)     |          9.15 |             10.44 |              12.99 |                  13.21 |              -1.42 |                      10.21 |                       -0.3  |                  5.58 |                      nan   |
| Quantile HGB Champion (Uncensored)    |          8.81 |              9.51 |              12.4  |                  12.03 |               0.82 |                       9.39 |                        1.93 |                  4.55 |                       66.7 |

### By-Item Holdout Errors
| item_id   | item_name               | meal_slot     |   n |   mae |   bias |   latent_mae |
|:----------|:------------------------|:--------------|----:|------:|-------:|-------------:|
| ITEM-01   | Veg Paneer Thali        | lunch         |  14 | 12.21 |   1.46 |        11.75 |
| ITEM-02   | Masala Dosa             | lunch         |  14 | 11.04 |   5.75 |        11.32 |
| ITEM-03   | Curd Rice Bowl          | lunch         |  14 |  6.17 |   1.71 |         5.85 |
| ITEM-04   | Veg Puff                | evening_snack |  14 |  7.21 |   1.55 |         8.14 |
| ITEM-05   | Samosa Plate            | evening_snack |  14 | 10.39 |  -5.99 |         9.58 |
| ITEM-06   | Masala Chai & Snack Cup | evening_snack |  14 | 10.05 |   0.42 |         9.71 |

### Top 3 Holdout Error Examples
| service_date   | item_id   | item_name               | day_type   | weather   |   unconstrained_demand_est |   pred_mean |   abs_error |   signed_error |
|:---------------|:----------|:------------------------|:-----------|:----------|---------------------------:|------------:|------------:|---------------:|
| 2026-09-24     | ITEM-01   | Veg Paneer Thali        | exam       | cloudy    |                       63   |      102.94 |       39.94 |          39.94 |
| 2026-09-23     | ITEM-02   | Masala Dosa             | exam       | sunny     |                       59   |       95.65 |       36.65 |          36.65 |
| 2026-09-22     | ITEM-06   | Masala Chai & Snack Cup | event      | sunny     |                      126.9 |       95.88 |       31.02 |         -31.02 |

### Three-Policy Cost Simulation (14-Day Holdout Horizon, Declared Assumptions per NFR-02)
| policy                                                   |   horizon_days |   total_prep_units |   total_waste_units |   total_lost_sales_units |   stockout_rate_pct |   waste_cost_inr |   lost_sales_cost_inr |   total_mismatch_cost_inr |   net_profit_inr |   cost_savings_vs_policy_a_inr |   profit_gain_vs_policy_a_inr |
|:---------------------------------------------------------|---------------:|-------------------:|--------------------:|-------------------------:|--------------------:|-----------------:|----------------------:|--------------------------:|-----------------:|-------------------------------:|------------------------------:|
| Policy A: Seasonal Rolling Baseline                      |             14 |               6335 |                 287 |                      500 |                50   |             9117 |                 19786 |                     28903 |           126081 |                              0 |                             0 |
| Policy B: Uncensored ML Median (Q50)                     |             14 |               6702 |                 483 |                      329 |                35.7 |            13699 |                 14042 |                     27741 |           127243 |                           1162 |                          1162 |
| Policy C: Cost-Aware Safe Quantity (Newsvendor + NFR-01) |             14 |               7035 |                 695 |                      208 |                25   |            18387 |                  9198 |                     27585 |           127399 |                           1318 |                          1318 |

### Acceptance Test Results (AT-01, AT-02, AT-03)
- **All Passed**: `True` (see `artifacts/acceptance_tests_evidence.md` for full JSON logs).

## 7. Safety & Limitations
- **Privacy**: Zero PII is collected or stored; all demand counts are aggregate item-slot totals.
- **Food-Safety Boundary (NFR-01)**: No automated food-safety judgments are made. Short-shelf-life items (`Masala Dosa` 2.0h, `Masala Chai` 2.5h) are capped at single-service safe limits.
- **Known Limitations & Confidence**: Holdout 80%-interval coverage is `66.7%` (below nominal 80%) primarily because unannounced campus events (`2026-09-18`) cannot be foreseen from the pre-service calendar. Synthetic data + 2-day spot counts assume constant turn-away arrival behavior across peak slots.

## 8. Conclusion & Appendix
Cost-aware Newsvendor planning paired with censoring-adjusted demand forecasts cuts holdout stock-outs in half (`50.0% -> 25.0%`) while saving `INR 1,318` over 14 days (`~INR 34,360` annualized across 26 two-week academic cycles under declared cost assumptions). Future work includes live POS integration, intra-day mid-service batch re-forecasting, and multi-week observed spot-count audits.

- **Source Repository**: `./` (`app.py`, `cli.py`, `src/`, `tests/`, `artifacts/`, `docs/`)