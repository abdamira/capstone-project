from __future__ import annotations

from typing import Any

import numpy as np


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    errors = y_true_arr - y_pred_arr
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    total_var = float(np.sum(np.square(y_true_arr - np.mean(y_true_arr))))
    residual_var = float(np.sum(np.square(errors)))
    r2 = 1.0 - residual_var / total_var if total_var > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def classification_accuracy(y_true: Any, y_pred: Any) -> float:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    return float(np.mean(y_true_arr == y_pred_arr))
