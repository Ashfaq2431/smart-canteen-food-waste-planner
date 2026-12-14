"""Demand forecasting models, chronological evaluation, uncertainty quantification, and artifacts (FR-02, FR-05, T4, T5)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config_loader import ROOT_DIR, load_config
from src.features import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, build_feature_table, chronological_split
from src.model_bundle import QUANTILES, DemandForecasterBundle


def _wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(100.0 * np.sum(np.abs(y_true - y_pred)) / max(denom, 1e-6))


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float = 0.75) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ],
        remainder="drop",
    )


def train_and_evaluate(
    cleaned_df: pd.DataFrame | None = None,
    config: Dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> Dict[str, Any]:
    """Train baseline + candidate ML models, evaluate on holdout, and persist versioned artifacts."""
    cfg = config or load_config()
    root = root_dir or ROOT_DIR
    proc_dir = root / "data" / "processed"
    art_dir = root / "artifacts"
    fig_dir = art_dir / "figures"
    model_dir = root / "models"
    for d in (art_dir, fig_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    df_clean = cleaned_df.copy() if cleaned_df is not None else pd.read_csv(proc_dir / "canteen_cleaned.csv")
    feat_df = build_feature_table(df_clean)

    # Merge audit latent demand ONLY for post-hoc evaluation reporting (never in features!)
    latent_path = root / "data" / "raw" / "synthetic_latent_eval_only.csv"
    if latent_path.exists():
        latent_df = pd.read_csv(latent_path)
        feat_df = feat_df.merge(
            latent_df[["service_date", "item_id", "true_unconstrained_demand", "was_censored_truth"]],
            on=["service_date", "item_id"],
            how="left",
        )
    else:
        feat_df["true_unconstrained_demand"] = feat_df["unconstrained_demand_est"]
        feat_df["was_censored_truth"] = feat_df["is_censored"]

    train_df, val_df, holdout_df = chronological_split(
        feat_df,
        start_date=cfg["data"]["start_date"],
        train_days=int(cfg["data"]["train_days"]),
        val_days=int(cfg["data"]["val_days"]),
    )
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    X_train = train_df[FEATURE_COLS]
    y_train_unc = train_df["unconstrained_demand_est"].values
    y_train_obs = train_df["units_sold"].values

    X_val = val_df[FEATURE_COLS]
    y_val_unc = val_df["unconstrained_demand_est"].values

    X_tv = train_val_df[FEATURE_COLS]
    y_tv_unc = train_val_df["unconstrained_demand_est"].values
    y_tv_obs = train_val_df["units_sold"].values

    X_hold = holdout_df[FEATURE_COLS]
    y_hold_unc = holdout_df["unconstrained_demand_est"].values
    y_hold_latent = holdout_df["true_unconstrained_demand"].values

    seed = int(cfg["project"]["random_seed"])

    # 1. Seasonal / Rolling Baseline (no ML, regime-aware rolling mean + historical event lift)
    # Estimate event lift strictly on train_val
    ev_mask = train_val_df["event_flag"] == 1
    non_ev_mask = train_val_df["event_flag"] == 0
    ev_lift = float(
        train_val_df.loc[ev_mask, "unconstrained_demand_est"].mean()
        / max(1.0, train_val_df.loc[non_ev_mask, "unconstrained_demand_est"].mean())
    )
    baseline_val_pred = val_df["regime_rolling_14_obs"].values * np.where(val_df["event_flag"] == 1, ev_lift, 1.0)
    baseline_hold_pred = holdout_df["regime_rolling_14_obs"].values * np.where(holdout_df["event_flag"] == 1, ev_lift, 1.0)

    # 2. Naive Censored GBR (trained on observed units_sold to demonstrate censoring bias in AT-01)
    naive_gbr = Pipeline(
        [
            ("prep", _build_preprocessor()),
            ("reg", HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=150, min_samples_leaf=8, random_state=seed)),
        ]
    )
    naive_gbr.fit(X_tv, y_tv_obs)
    naive_val_pred = np.maximum(0.0, naive_gbr.predict(X_val))
    naive_hold_pred = np.maximum(0.0, naive_gbr.predict(X_hold))

    # 3. Ridge Regression (Uncensored target)
    ridge_pipe = Pipeline(
        [
            ("prep", _build_preprocessor()),
            ("reg", Ridge(alpha=6.0, random_state=seed)),
        ]
    )
    ridge_pipe.fit(X_train, y_train_unc)
    ridge_val_pred = np.maximum(0.0, ridge_pipe.predict(X_val))
    ridge_pipe.fit(X_tv, y_tv_unc)
    ridge_hold_pred = np.maximum(0.0, ridge_pipe.predict(X_hold))

    # 4. Random Forest Regressor (Uncensored target)
    rf_pipe = Pipeline(
        [
            ("prep", _build_preprocessor()),
            ("reg", RandomForestRegressor(n_estimators=220, max_depth=9, min_samples_leaf=3, random_state=seed, n_jobs=1)),
        ]
    )
    rf_pipe.fit(X_train, y_train_unc)
    rf_val_pred = np.maximum(0.0, rf_pipe.predict(X_val))
    rf_pipe.fit(X_tv, y_tv_unc)
    rf_hold_pred = np.maximum(0.0, rf_pipe.predict(X_hold))

    # 5. Champion: Quantile + Mean HistGradientBoosting (Uncensored target)
    hgb_mean_pipe = Pipeline(
        [
            ("prep", _build_preprocessor()),
            ("reg", HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=180, min_samples_leaf=8, l2_regularization=1.0, random_state=seed)),
        ]
    )
    hgb_mean_pipe.fit(X_train, y_train_unc)
    hgb_val_pred = np.maximum(0.0, hgb_mean_pipe.predict(X_val))

    # Split-conformal calibration on validation fold (fit quantiles on Train, calibrate margin on Val)
    val_q10_pipe = Pipeline(
        [
            ("prep", _build_preprocessor()),
            ("reg", HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_depth=4, learning_rate=0.06, max_iter=180, min_samples_leaf=8, l2_regularization=1.0, random_state=seed)),
        ]
    )
    val_q90_pipe = Pipeline(
        [
            ("prep", _build_preprocessor()),
            ("reg", HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_depth=4, learning_rate=0.06, max_iter=180, min_samples_leaf=8, l2_regularization=1.0, random_state=seed)),
        ]
    )
    val_q10_pipe.fit(X_train, y_train_unc)
    val_q90_pipe.fit(X_train, y_train_unc)
    val_q10 = np.maximum(0.0, val_q10_pipe.predict(X_val))
    val_q90 = np.maximum(val_q10, val_q90_pipe.predict(X_val))
    nonconf_scores = np.maximum(val_q10 - y_val_unc, y_val_unc - val_q90)
    n_val = len(nonconf_scores)
    conf_level = min(0.95, 0.80 * (1.0 + 1.0 / max(1, n_val)))
    conformal_margin_80 = float(max(0.0, np.quantile(nonconf_scores, conf_level)))

    # Refit on train+val for final saved champion model
    hgb_mean_pipe.fit(X_tv, y_tv_unc)

    quantile_pipes: Dict[float, Pipeline] = {}
    for q in QUANTILES:
        q_pipe = Pipeline(
            [
                ("prep", _build_preprocessor()),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q,
                        max_depth=4,
                        learning_rate=0.06,
                        max_iter=180,
                        min_samples_leaf=8,
                        l2_regularization=1.0,
                        random_state=seed,
                    ),
                ),
            ]
        )
        q_pipe.fit(X_tv, y_tv_unc)
        quantile_pipes[q] = q_pipe

    # Residual std by item on validation fold
    val_df_res = val_df[["item_id"]].copy()
    val_df_res["abs_err"] = np.abs(y_val_unc - hgb_val_pred)
    res_std_by_item = (val_df_res.groupby("item_id")["abs_err"].mean() * 1.253).to_dict()

    bundle = DemandForecasterBundle(
        model_version=cfg["project"]["model_version"],
        mean_pipeline=hgb_mean_pipe,
        quantile_pipelines=quantile_pipes,
        naive_censored_pipeline=naive_gbr,
        feature_cols=FEATURE_COLS,
        residual_std_by_item={k: float(v) for k, v in res_std_by_item.items()},
        conformal_margin_80=round(conformal_margin_80, 3),
        trained_at=datetime.now().isoformat(timespec="seconds"),
    )

    hold_unc_preds = bundle.predict_with_uncertainty(holdout_df)
    hgb_hold_pred = hold_unc_preds["pred_mean"].values

    # Build Results Table (Section 12.6 / Section 13)
    models_preds = [
        ("Seasonal Rolling Baseline (Observed)", baseline_val_pred, baseline_hold_pred),
        ("Naive GBR (Trained on Censored Sales)", naive_val_pred, naive_hold_pred),
        ("Ridge Regression (Uncensored Target)", ridge_val_pred, ridge_hold_pred),
        ("Random Forest (Uncensored Target)", rf_val_pred, rf_hold_pred),
        ("Quantile HGB Champion (Uncensored)", hgb_val_pred, hgb_hold_pred),
    ]

    results_rows: List[Dict[str, Any]] = []
    for name, val_p, hold_p in models_preds:
        row = {
            "model_name": name,
            "val_mae_est": round(float(mean_absolute_error(y_val_unc, val_p)), 2),
            "holdout_mae_est": round(float(mean_absolute_error(y_hold_unc, hold_p)), 2),
            "holdout_rmse_est": round(float(root_mean_squared_error(y_hold_unc, hold_p)), 2),
            "holdout_wape_est_pct": round(_wape(y_hold_unc, hold_p), 2),
            "holdout_bias_est": round(float(np.mean(hold_p - y_hold_unc)), 2),
            "holdout_mae_latent_truth": round(float(mean_absolute_error(y_hold_latent, hold_p)), 2),
            "holdout_bias_latent_truth": round(float(np.mean(hold_p - y_hold_latent)), 2),
            "holdout_pinball_q75": round(_pinball_loss(y_hold_unc, hold_p, 0.75), 2),
        }
        if "Champion" in name:
            cov_80 = float(
                np.mean(
                    (y_hold_unc >= hold_unc_preds["pred_q10"].values)
                    & (y_hold_unc <= hold_unc_preds["pred_q90"].values)
                )
            )
            row["interval_80_coverage_pct"] = round(100.0 * cov_80, 1)
        else:
            row["interval_80_coverage_pct"] = None
        results_rows.append(row)

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(art_dir / "results_table.csv", index=False)
    (art_dir / "results_table.md").write_text(results_df.to_markdown(index=False), encoding="utf-8")

    # Assemble detailed Holdout Predictions & Error Table (T5, Section 13)
    holdout_out = holdout_df.copy()
    holdout_out["baseline_pred"] = np.round(baseline_hold_pred, 2)
    for col in hold_unc_preds.columns:
        holdout_out[col] = hold_unc_preds[col].values
    holdout_out["abs_error"] = np.round(np.abs(holdout_out["pred_mean"] - holdout_out["unconstrained_demand_est"]), 2)
    holdout_out["signed_error"] = np.round(holdout_out["pred_mean"] - holdout_out["unconstrained_demand_est"], 2)
    holdout_out["latent_abs_error"] = np.round(np.abs(holdout_out["pred_mean"] - holdout_out["true_unconstrained_demand"]), 2)
    holdout_out.to_csv(art_dir / "holdout_predictions.csv", index=False)

    # Subset error breakdown (by item & by day_type)
    subset_item_err = (
        holdout_out.groupby(["item_id", "item_name", "meal_slot"])
        .agg(
            n=("service_date", "count"),
            mae=("abs_error", "mean"),
            bias=("signed_error", "mean"),
            latent_mae=("latent_abs_error", "mean"),
        )
        .reset_index()
    )
    subset_item_err.to_csv(art_dir / "holdout_errors_by_item.csv", index=False)

    top_errors = holdout_out.sort_values("abs_error", ascending=False)[
        [
            "service_date",
            "item_id",
            "item_name",
            "meal_slot",
            "day_type",
            "weather",
            "event_flag",
            "units_prepared",
            "units_sold",
            "unconstrained_demand_est",
            "true_unconstrained_demand",
            "baseline_pred",
            "pred_mean",
            "pred_q10",
            "pred_q90",
            "abs_error",
            "signed_error",
        ]
    ]
    top_errors.to_csv(art_dir / "holdout_errors.csv", index=False)

    # Save versioned model bundle & metadata (T6)
    model_path = model_dir / "demand_forecaster_v1.joblib"
    joblib.dump(bundle, model_path)

    metadata = {
        "model_version": cfg["project"]["model_version"],
        "trained_at": bundle.trained_at,
        "random_seed": seed,
        "split": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "holdout_rows": int(len(holdout_df)),
            "train_date_range": [str(train_df["service_date"].min()), str(train_df["service_date"].max())],
            "val_date_range": [str(val_df["service_date"].min()), str(val_df["service_date"].max())],
            "holdout_date_range": [str(holdout_df["service_date"].min()), str(holdout_df["service_date"].max())],
        },
        "features": FEATURE_COLS,
        "quantiles": list(QUANTILES),
        "conformal_margin_80": bundle.conformal_margin_80,
        "champion_metrics": results_rows[-1],
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (art_dir / "experiments.json").write_text(
        json.dumps({"metadata": metadata, "results": results_rows}, indent=2),
        encoding="utf-8",
    )

    # Visualization 4: Holdout Forecast vs Baseline & Uncertainty Interval for top items
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), dpi=160, sharex=True)
    for ax, target_item in zip(axes, ["ITEM-01", "ITEM-05"]):
        sub = holdout_out[holdout_out["item_id"] == target_item].sort_values("service_date")
        dt_x = pd.to_datetime(sub["service_date"])
        ax.fill_between(dt_x, sub["pred_q10"], sub["pred_q90"], color="#3498db", alpha=0.18, label="P10-P90 Prediction Interval")
        ax.plot(dt_x, sub["unconstrained_demand_est"], marker="o", color="#111111", linewidth=2.0, label="Uncensored Demand Estimate")
        ax.plot(dt_x, sub["pred_mean"], marker="s", color="#1f77b4", linewidth=2.0, label="Champion ML Forecast")
        ax.plot(dt_x, sub["baseline_pred"], linestyle="--", color="#e67e22", linewidth=1.8, label="Seasonal Rolling Baseline")
        ax.plot(dt_x, sub["pred_naive_censored"], linestyle=":", color="#c0392b", linewidth=1.8, label="Naive Censored Model (AT-01 Bias)")
        item_nm = sub["item_name"].iloc[0]
        ax.set_title(f"{target_item}: {item_nm} — Holdout Forecast & Uncertainty Interval", fontweight="bold", fontsize=10)
        ax.set_ylabel("Units")
        ax.legend(loc="upper left", fontsize=8, ncol=3)

    axes[1].set_xlabel("Holdout Service Date (Weeks 7–8)")
    plt.tight_layout()
    fig4_path = fig_dir / "fig4_baseline_vs_ml_holdout.png"
    plt.savefig(fig4_path, dpi=160)
    plt.close(fig)

    return {
        "bundle": bundle,
        "results_df": results_df,
        "holdout_out": holdout_out,
        "subset_item_err": subset_item_err,
        "top_errors": top_errors,
        "model_path": model_path,
        "fig4_path": fig4_path,
    }


if __name__ == "__main__":
    out = train_and_evaluate()
    print(out["results_df"].to_string(index=False))
