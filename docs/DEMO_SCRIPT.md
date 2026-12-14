# 3–5 Minute Live Demonstration Script (ML-05 / CP-5)

**Total Duration**: ~4 minutes  
**Pre-launch**:
```powershell
python -m src.pipeline
streamlit run app.py
```

---

## Minute 0:00 – 0:45 | Problem Framing & Food-Safety Boundary (SRS Sec 01, 04, NFR-01)
1. Open the Streamlit dashboard (`http://localhost:8509`).
2. Point out the header metadata (`ML-05`, Model `v1.0.0`) and the **NFR-01 Food-Safety Guardrail banner**: clarify that the tool provides *prep decision support* under shelf-life/batch caps and never makes automated food-safety judgments.

## Minute 0:45 – 1:45 | Inventory Audit, Censoring & Closure Correction (CP-1, FR-01, FR-03, NFR-03)
1. Switch to **Tab 3 (Ledger Reconciliation & Closures)**.
2. Show the audit summary: `321 RECONCILED_OK`, `2 MISMATCH_AUDIT_REQUIRED` (where `prepared != sold + leftover` with `disposal = 0`), `1 RECONCILED_WITH_DISPOSAL`, and `155` stock-out censored rows.
3. Point out `2026-09-04` (unplanned maintenance closure corrected via NFR-03 override so `0` closure sales do not distort next-day rolling lags).

## Minute 1:45 – 2:45 | Next-Service Prep, Event Cancellation & Manager Override (AT-02, FR-05)
1. Switch to **Tab 1 (Next-Service Prep & Override)**.
2. Set `event_flag = Event Active (1)` and `weather = rainy`, noting the per-item P10–P90 prediction intervals and critical fractiles.
3. Toggle `event_flag` to `No Event / Cancelled (0)` (**AT-02**): show total recommended prep drops immediately (e.g., `Samosa Plate` and `Veg Paneer Thali` adjust down).
4. Submit a quick **Manager Override** with a reason and confirm it logs to `artifacts/manager_overrides.csv`.

## Minute 2:45 – 3:45 | Live Mentor Penalty / Perishability Variation (CP-5, AT-03, FR-04)
1. Move to the **Sidebar -> Shortage Penalty Multiplier** slider (**AT-03 / CP-5**).
2. Switch to **Tab 2 (Three-Policy Cost Simulator)** and show Policy A (`INR 28,903` mismatch cost, `50.0%` stock-outs) vs. Policy C (`INR 27,585` mismatch cost, `25.0%` stock-outs, `+INR 1,318` profit gain over 14 holdout days).
3. Drag **Shortage Penalty Multiplier** from `1.00x` up to `2.25x` and toggle **Enforce Shelf-Life & Batch Safety Caps (NFR-01)** on/off to show how critical fractiles rise while NFR-01 keeps short shelf-life items (`Masala Dosa`, `Masala Chai`) safely capped.

## Minute 3:45 – 4:15 | Acceptance Tests & Closing (Tab 4 / CLI)
1. Open **Tab 4** and click **Run Acceptance Tests Now** showing `AT-01`, `AT-02`, `AT-03` all `PASS`, plus the `2026-09-18` surprising demand day error case.
2. Mention CLI reproducibility (`python cli.py verify` and `python -m pytest -v`).
