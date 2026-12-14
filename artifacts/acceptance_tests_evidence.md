# Acceptance Test Evidence Log (ML-05)

- **Executed At**: `2026-12-14T22:38:01`
- **Model Version**: `1.0.0`
- **Overall Status**: `ALL PASSED`

## AT-01: A best-selling item sells out early — `PASS`
Model does NOT equate observed sales with unconstrained demand; spot-count + Tobit uncensoring lifts censored forecasts above naive observed-sales predictions.

```json
{
  "bestseller_item": "ITEM-05 (Samosa Plate)",
  "censored_days_count": 36,
  "mean_observed_sold_when_censored": 103.06,
  "mean_uncensored_estimate_when_censored": 124.16,
  "holdout_censored_champion_pred_mean": 92.33,
  "holdout_censored_naive_censored_pred_mean": 78.89,
  "censoring_uplift_delta": 13.44
}
```

## AT-02: One planned event is cancelled — `PASS`
Cancelling the planned event immediately lowers demand forecasts and recommended prep quantities across menu items.

```json
{
  "tested_event_date": "2026-09-22",
  "total_planned_prep_units": 652,
  "total_cancelled_prep_units": 558,
  "net_prep_reduction_units": 94,
  "item_breakdown": [
    {
      "item_id": "ITEM-04",
      "item_name": "Veg Puff",
      "planned_event_forecast": 93.3,
      "cancelled_event_forecast": 83.5,
      "planned_prep_units": 101,
      "cancelled_prep_units": 88,
      "prep_reduction": 13
    },
    {
      "item_id": "ITEM-05",
      "item_name": "Samosa Plate",
      "planned_event_forecast": 140.4,
      "cancelled_event_forecast": 118.2,
      "planned_prep_units": 148,
      "cancelled_prep_units": 131,
      "prep_reduction": 17
    },
    {
      "item_id": "ITEM-06",
      "item_name": "Masala Chai & Snack Cup",
      "planned_event_forecast": 95.9,
      "cancelled_event_forecast": 76.9,
      "planned_prep_units": 103,
      "cancelled_prep_units": 86,
      "prep_reduction": 17
    },
    {
      "item_id": "ITEM-01",
      "item_name": "Veg Paneer Thali",
      "planned_event_forecast": 130.2,
      "cancelled_event_forecast": 102.2,
      "planned_prep_units": 128,
      "cancelled_prep_units": 100,
      "prep_reduction": 28
    },
    {
      "item_id": "ITEM-02",
      "item_name": "Masala Dosa",
      "planned_event_forecast": 102.2,
      "cancelled_event_forecast": 91.2,
      "planned_prep_units": 108,
      "cancelled_prep_units": 95,
      "prep_reduction": 13
    },
    {
      "item_id": "ITEM-03",
      "item_name": "Curd Rice Bowl",
      "planned_event_forecast": 61.5,
      "cancelled_event_forecast": 57.7,
      "planned_prep_units": 64,
      "cancelled_prep_units": 58,
      "prep_reduction": 6
    }
  ]
}
```

## AT-03: Mentor changes shortage penalty — `PASS`
Increasing the shortage penalty raises the Newsvendor critical fractile and recommended prep quantities, trading higher waste cost for fewer stock-outs.

```json
{
  "scenarios": [
    {
      "scenario": "Low Penalty (0.5x)",
      "shortage_multiplier": 0.5,
      "mean_critical_fractile": 0.5906,
      "total_prep_units": 6913,
      "total_waste_units": 605,
      "total_lost_sales_units": 240,
      "waste_cost_inr": 16190.0,
      "lost_sales_cost_inr": 8172.5,
      "stockout_rate_pct": 28.6
    },
    {
      "scenario": "Baseline Penalty (1.0x)",
      "shortage_multiplier": 1.0,
      "mean_critical_fractile": 0.6461,
      "total_prep_units": 7035,
      "total_waste_units": 695,
      "total_lost_sales_units": 208,
      "waste_cost_inr": 18387.0,
      "lost_sales_cost_inr": 9198.0,
      "stockout_rate_pct": 25.0
    },
    {
      "scenario": "High Mentor Penalty (2.5x)",
      "shortage_multiplier": 2.5,
      "mean_critical_fractile": 0.7479,
      "total_prep_units": 7297,
      "total_waste_units": 900,
      "total_lost_sales_units": 151,
      "waste_cost_inr": 23742.0,
      "lost_sales_cost_inr": 11101.0,
      "stockout_rate_pct": 19.0
    }
  ]
}
```
