# Data Source & Provenance Manifest (ML-05)

- **Project**: ML-05 — Smart Canteen Food Waste Planner
- **Source Classification (SRS Section 05)**: Transparent synthetic daily canteen log over 56 days (8 weeks) paired with 2 days of observed counter spot counts (`2026-08-21`, `2026-09-11`).
- **License & Permissions**: Synthetically generated academic dataset (CC-BY-4.0) with deterministic seed `42`. No personally identifiable student or staff data is collected.
- **Immutability Rule (T2 / CP-2)**: Files inside `data/raw/` are never modified after creation. Observed sales are never overwritten or fabricated; stock-out censoring is modeled explicitly in `data/processed/`.

## Raw File Inventory

| File | Rows | SHA-256 (prefix) | Purpose |
|---|---:|---|---|
| `data/raw/canteen_daily_log_raw.csv` | 336 | `da33078dfa2b459f...` | Daily item-level prep, sales, leftover, and disposal log |
| `data/raw/event_calendar_raw.csv` | 56 | `90717cb94b8079b7...` | Exam schedules, events, weather, and planned closures |
| `data/raw/spot_counts_2days.csv` | 7 | `30ec7ec32974a8f2...` | 2 days of manual queue turn-away counts during stock-outs |
| `data/raw/synthetic_latent_eval_only.csv` | 336 | `36c7930b757408bf...` | Holdout policy simulation audit truth (never used in training) |

## Schema Fields
`service_date`, `meal_slot`, `item_id`, `units_prepared`, `units_sold`, `leftover_units`, `documented_disposal`, `disposal_reason`, `price_band`, `event_flag`, `day_type`.
