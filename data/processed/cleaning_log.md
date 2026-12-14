# Cleaning & Inventory Reconciliation Log (FR-01 / T2 / NFR-03)

- **Total rows processed**: 336
- **Open service rows**: 324 | **Closure rows**: 12
- **Censored stock-out rows**: 155 (47.84% of open-day item-services)
- **Spot-count empirical uplift multiplier**: `1.274x`

## FR-01 Reconciliation Status Breakdown

- `RECONCILED_OK`: 321 rows
- `CLOSED_DAY_ZERO`: 12 rows
- `MISMATCH_AUDIT_REQUIRED`: 2 rows
- `RECONCILED_WITH_DISPOSAL`: 1 rows

## Logged Schema & Closure Fixes

| Row | Field | Raw | Cleaned | Action |
|---:|---|---|---|---|
| 12 | `service_date` | `12/08/2026` | `2026-08-12` | Standardized mixed date format to ISO YYYY-MM-DD |
| 77 | `service_date` | `22/08/2026` | `2026-08-22` | Standardized mixed date format to ISO YYYY-MM-DD |
| 145 | `service_date` | `03/09/2026` | `2026-09-03` | Standardized mixed date format to ISO YYYY-MM-DD |
| 25 | `meal_slot` | `Lunch ` | `lunch` | Normalized casing and stripped trailing whitespace |
| 64 | `meal_slot` | `EVENING_SNACK` | `evening_snack` | Normalized casing and stripped trailing whitespace |
| 103 | `price_band` | `Premium ` | `premium` | Normalized casing and stripped trailing whitespace |
| 190 | `day_type` | `Exam ` | `exam` | Normalized casing and stripped trailing whitespace |
| 38 | `leftover_units` | `NaN` | `0` | Imputed missing leftover_units via prepared - sold - documented_disposal |
| 118 | `leftover_units` | `NaN` | `0` | Imputed missing leftover_units via prepared - sold - documented_disposal |
| 224 | `leftover_units` | `NaN` | `0` | Imputed missing leftover_units via prepared - sold - documented_disposal |
| 150 | `day_type` | `regular` | `closure` | Applied NFR-03 closure override: Unplanned Main Kitchen Water & Power Maintenance Closure |
| 151 | `day_type` | `regular` | `closure` | Applied NFR-03 closure override: Unplanned Main Kitchen Water & Power Maintenance Closure |
| 152 | `day_type` | `regular` | `closure` | Applied NFR-03 closure override: Unplanned Main Kitchen Water & Power Maintenance Closure |
| 153 | `day_type` | `regular` | `closure` | Applied NFR-03 closure override: Unplanned Main Kitchen Water & Power Maintenance Closure |
| 154 | `day_type` | `regular` | `closure` | Applied NFR-03 closure override: Unplanned Main Kitchen Water & Power Maintenance Closure |
| 155 | `day_type` | `regular` | `closure` | Applied NFR-03 closure override: Unplanned Main Kitchen Water & Power Maintenance Closure |