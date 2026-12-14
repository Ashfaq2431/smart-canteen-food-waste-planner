"""Serializable demand forecaster bundle class for ML-05."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


class DemandForecasterBundle:
    """Versioned model bundle supporting mean + conformal-calibrated quantile uncertainty forecasts."""

    def __init__(
        self,
        model_version: str,
        mean_pipeline: Pipeline,
        quantile_pipelines: Dict[float, Pipeline],
        naive_censored_pipeline: Pipeline,
        feature_cols: List[str],
        residual_std_by_item: Dict[str, float],
        conformal_margin_80: float,
        trained_at: str,
    ) -> None:
        self.model_version = model_version
        self.mean_pipeline = mean_pipeline
        self.quantile_pipelines = quantile_pipelines
        self.naive_censored_pipeline = naive_censored_pipeline
        self.feature_cols = feature_cols
        self.residual_std_by_item = residual_std_by_item
        self.conformal_margin_80 = conformal_margin_80
        self.trained_at = trained_at

    def predict_with_uncertainty(self, df_features: pd.DataFrame) -> pd.DataFrame:
        X = df_features[self.feature_cols]
        pred_mean = np.maximum(0.0, self.mean_pipeline.predict(X))
        pred_naive = np.maximum(0.0, self.naive_censored_pipeline.predict(X))

        q_matrix = np.column_stack(
            [np.maximum(0.0, self.quantile_pipelines[q].predict(X)) for q in QUANTILES]
        )
        # Apply split-conformal calibration to outer bounds while keeping median untouched
        q_matrix[:, 0] = np.maximum(0.0, q_matrix[:, 0] - self.conformal_margin_80)
        q_matrix[:, 1] = np.maximum(0.0, q_matrix[:, 1] - 0.5 * self.conformal_margin_80)
        q_matrix[:, 3] = q_matrix[:, 3] + 0.5 * self.conformal_margin_80
        q_matrix[:, 4] = q_matrix[:, 4] + self.conformal_margin_80
        q_matrix = np.maximum.accumulate(q_matrix, axis=1)

        out = pd.DataFrame(
            {
                "pred_mean": np.round(pred_mean, 2),
                "pred_naive_censored": np.round(pred_naive, 2),
                "pred_q10": np.round(q_matrix[:, 0], 2),
                "pred_q25": np.round(q_matrix[:, 1], 2),
                "pred_q50": np.round(q_matrix[:, 2], 2),
                "pred_q75": np.round(q_matrix[:, 3], 2),
                "pred_q90": np.round(q_matrix[:, 4], 2),
            },
            index=df_features.index,
        )
        item_floor = df_features["item_id"].map(lambda i: self.residual_std_by_item.get(i, 6.0)).values
        iqr_std = (out["pred_q90"].values - out["pred_q10"].values) / 2.563
        out["pred_std"] = np.round(np.maximum(iqr_std, item_floor * 0.65), 2)
        return out
