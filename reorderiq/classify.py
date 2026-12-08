"""Demand pattern (Syntetos-Boylan), ABC, XYZ and dead-stock rules."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
ABC_A_SHARE = 0.80
ABC_B_SHARE = 0.95
ABC_WINDOW_DAYS = 180
XYZ_X_CV = 0.5
XYZ_Y_CV = 1.0
DEAD_NO_SALE_DAYS = 60
DEAD_COVER_DAYS = 180


def adi_cv2(demand: np.ndarray | pd.Series) -> tuple[float, float]:
    """ADI (mean gap between non-zero days) and CV squared of non-zero sizes."""
    values = np.asarray(demand, dtype=float)
    days = np.flatnonzero(values > 0)
    if len(days) < 2:
        return math.inf, 0.0
    sizes = values[days]
    return float(np.diff(days).mean()), float((sizes.std(ddof=0) / sizes.mean()) ** 2)


def demand_pattern(adi: float, cv2: float) -> str:
    """Smooth, Erratic, Intermittent or Lumpy."""
    if adi < ADI_CUTOFF:
        return "Smooth" if cv2 < CV2_CUTOFF else "Erratic"
    return "Intermittent" if cv2 < CV2_CUTOFF else "Lumpy"


def abc_classes(values: dict[str, float]) -> dict[str, str]:
    """Rank by value; cumulative share <= 80% is A, <= 95% is B, the rest C."""
    total = sum(values.values())
    if total <= 0:
        return {sku: "C" for sku in values}
    result: dict[str, str] = {}
    running = 0.0
    for sku, value in sorted(values.items(), key=lambda kv: (-kv[1], kv[0])):
        running += value
        share = running / total
        if share <= ABC_A_SHARE + 1e-9:
            result[sku] = "A"
        elif share <= ABC_B_SHARE + 1e-9:
            result[sku] = "B"
        else:
            result[sku] = "C"
    return result


def xyz_class(demand: np.ndarray | pd.Series) -> str:
    """CV of weekly demand over complete 7-day blocks ending at the as-of date."""
    values = np.asarray(demand, dtype=float)
    weeks = len(values) // 7
    if weeks == 0:
        return "Z"
    totals = values[-weeks * 7:].reshape(weeks, 7).sum(axis=1)
    if totals.mean() <= 0:
        return "Z"
    cv = totals.std(ddof=0) / totals.mean()
    if cv <= XYZ_X_CV:
        return "X"
    return "Y" if cv <= XYZ_Y_CV else "Z"


def is_dead_stock(demand: np.ndarray | pd.Series, stock: float, days_of_cover: float) -> bool:
    """No sales in the last 60 days with stock held, or more than 180 days of cover."""
    recent = np.asarray(demand, dtype=float)[-DEAD_NO_SALE_DAYS:]
    return bool((recent.sum() <= 0 and stock > 0) or days_of_cover > DEAD_COVER_DAYS)
