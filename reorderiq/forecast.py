"""Four simple forecasting models, chosen per SKU by holdout error."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

MA = "Moving average (28d)"
SES = "Exponential smoothing"
SNAIVE = "Seasonal naive (7d)"
CROSTON = "Croston SBA"
BASELINE = "Naive mean (baseline)"

MA_WINDOW = 28
SES_ALPHAS = (0.1, 0.2, 0.3, 0.4, 0.5)
SEASON = 7
SEASONAL_MIN_HISTORY = 56
CROSTON_ALPHA = 0.1
TIE_TOLERANCE = 0.02


@dataclass
class ForecastResult:
    """Selected model and the evidence for choosing it."""

    model_name: str
    daily_rate: float
    weekly_pattern: list[float] | None
    score: float
    baseline_score: float
    improvement_pct: float | None
    eligible_models: list[str]
    scores: dict[str, float]


def holdout_length(history: int) -> int:
    """H = max(14, min(28, 20% of history))."""
    return max(14, min(28, int(history * 0.2)))


def _smooth_path(values: np.ndarray, alpha: float) -> np.ndarray:
    """level[t] = alpha * values[t] + (1 - alpha) * level[t - 1], starting at values[0].

    Vectorised equivalent of the recursive exponential-smoothing update. scipy's
    lfilter computes y[n] = alpha * x[n] + zi with y[0] = alpha * x[0] + zi[0], so
    zi = (1 - alpha) * values[0] makes the first level exactly values[0], matching
    the recursive definition.
    """
    values = np.asarray(values, dtype=float)
    levels, _ = lfilter(
        [alpha], [1.0, alpha - 1.0], values, zi=[(1.0 - alpha) * values[0]]
    )
    return levels


def ses_level(train: np.ndarray) -> float:
    """Smoothed level, with alpha picked by one-step squared error on the training data."""
    values = np.asarray(train, dtype=float)
    best_error, best_level = float("inf"), 0.0
    for alpha in SES_ALPHAS:
        levels = _smooth_path(values, alpha)
        # One-step-ahead forecast for values[t] (t >= 1) is levels[t - 1].
        error = float(np.square(values[1:] - levels[:-1]).sum())
        level = float(levels[-1])
        if error < best_error:
            best_error, best_level = error, level
    return best_level


def croston_sba(train: np.ndarray, alpha: float = CROSTON_ALPHA) -> float:
    """Croston's method with the Syntetos-Boylan bias correction (daily rate)."""
    days = np.flatnonzero(train > 0)
    if len(days) == 0:
        return 0.0
    sizes = train[days].astype(float)
    size = float(_smooth_path(sizes, alpha)[-1])
    gaps = np.concatenate(([float(days[0] + 1)], np.diff(days).astype(float)))
    interval = float(_smooth_path(gaps, alpha)[-1])
    return (1.0 - alpha / 2.0) * size / interval


def predict(model: str, train: np.ndarray, horizon: int) -> np.ndarray:
    """Daily forecast for the next `horizon` days after the training data."""
    if model == SNAIVE:
        return np.resize(train[-SEASON:], horizon).astype(float)
    if model == MA:
        rate = float(train[-MA_WINDOW:].mean())
    elif model == SES:
        rate = ses_level(train)
    elif model == CROSTON:
        rate = croston_sba(train)
    else:
        rate = float(train.mean())
    return np.full(horizon, rate)


def backtest_score(forecast: np.ndarray, actual: np.ndarray) -> float:
    """Mean absolute error of 7-day totals over rolling windows."""
    window = np.ones(SEASON)
    error = np.convolve(forecast, window, "valid") - np.convolve(actual, window, "valid")
    return float(np.abs(error).mean())


def eligible_models(history: int, pattern: str) -> list[str]:
    """Candidates in order of simplicity (the tie-break order)."""
    models = [MA, SES]
    if history >= SEASONAL_MIN_HISTORY:
        models.append(SNAIVE)
    if pattern in ("Intermittent", "Lumpy"):
        models.append(CROSTON)
    return models


def forecast_sku(demand: np.ndarray, pattern: str) -> ForecastResult:
    """Backtest every eligible model, pick one, and refit it on the full history."""
    values = np.asarray(demand, dtype=float)
    horizon = holdout_length(len(values))
    train, actual = values[:-horizon], values[-horizon:]
    models = eligible_models(len(values), pattern)
    scores = {m: backtest_score(predict(m, train, horizon), actual) for m in models}
    baseline = backtest_score(predict(BASELINE, train, horizon), actual)

    winners = {m: s for m, s in scores.items() if s < baseline - 1e-9}
    if winners:
        limit = min(winners.values()) * (1 + TIE_TOLERANCE) + 1e-9
        chosen = next(m for m in models if m in winners and winners[m] <= limit)
        score = winners[chosen]
        improvement: float | None = (baseline - score) / baseline * 100
    else:
        chosen, score, improvement = BASELINE, baseline, None

    future = predict(chosen, values, SEASON)
    return ForecastResult(
        model_name=chosen,
        daily_rate=max(0.0, float(future.mean())),
        weekly_pattern=[float(v) for v in future] if chosen == SNAIVE else None,
        score=score,
        baseline_score=baseline,
        improvement_pct=improvement,
        eligible_models=models,
        scores={**scores, BASELINE: baseline},
    )
