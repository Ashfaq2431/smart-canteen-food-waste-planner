# ML-05 One-Page Summary: Smart Canteen Food Waste Planner

- **Team / Student**: `TEAM-ML05-01` | **Mentor**: Assigned Mentor (Update Before Submission) | **Model**: `v1.0.0`
- **Scope & Safety (NFR-01)**: Next-service prep planning across 6 items and 2 meal slots; **no automated food-safety judgments**.

## Key Metrics & Findings
- **Data & Audit (FR-01 / NFR-03)**: 336 rows (56 days) + 2-day counter spot counts (`1.2736x` uplift); 16 cleaning fixes, 2 FR-01 mismatches flagged, 155 open-service rows (`47.84%`) stock-out censored.
- **Forecasting (FR-02 / FR-05)**: Quantile HGB Champion achieves **12.03% WAPE** (`9.51` MAE, `4.55` Pinball q75) vs. Seasonal Baseline (`12.44%` WAPE) and Naive Censored GBR (`17.00%` WAPE, `-7.71` bias).
- **Three-Policy Cost Impact (FR-04 / NFR-02, 14-Day Holdout)**: Policy C (Newsvendor + NFR-01 caps) cuts mismatch cost from **INR 28,903 -> INR 27,585**, halves stock-outs (**50.0% -> 25.0%**), and increases net profit by **INR 1,318** (`~INR 34,268` annualized).
- **Verification**: `AT-01`, `AT-02`, `AT-03` all **PASS**; `10/10` `pytest` checks passing.
