"""Deterministic explanation templates filled from computed numbers."""
from __future__ import annotations

import math
from datetime import date

from .forecast import BASELINE, TIE_TOLERANCE, ForecastResult
from .inventory import Plan

TEMPLATES = {
    "Critical": (
        "{action} Stock covers {cover}, less than the {lead}-day lead time, so it runs out "
        "around {stockout}. {evidence} Forecast {rate}/day. Reorder point is {rop}; you hold {position}."
    ),
    "High": (
        "{action} {evidence} Forecast {rate}/day, lead time {lead} days, so stock covers {cover}. "
        "Reorder point is {rop}; you hold {position}."
    ),
    "Watch": (
        "{action} You are within 7 days of demand of the reorder point. {evidence} Forecast {rate}/day, "
        "lead time {lead} days, stock covers {cover}. Reorder point is {rop}; you hold {position}."
    ),
    "OK": (
        "{action} {evidence} Forecast {rate}/day, lead time {lead} days, stock covers {cover}. "
        "Reorder point is {rop}; you hold {position}."
    ),
    "Dead stock": (
        "Review before reordering (formula quantity: {qty} units, as of {as_of}). This item looks like "
        "dead stock: {sold} units sold in the last 60 days and stock covers {cover}. {evidence} "
        "Forecast {rate}/day, lead time {lead} days. Reorder point is {rop}; you hold {position}."
    ),
    "Insufficient history": (
        "No order recommendation (0 units) as of {as_of}. Only {history} days of history; {minimum} are "
        "needed to forecast. Demand so far looks {pattern}, no model was backtested, and {units} units "
        "were sold in that time."
    ),
}


def _number(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _cover(days: float) -> str:
    return f"{days:,.1f} days" if math.isfinite(days) else "an unlimited time (no forecast demand)"


def _day(value: date | None) -> str:
    return value.isoformat() if value else "no date (no forecast demand)"


def model_evidence(pattern: str, forecast: ForecastResult) -> str:
    """One sentence on the pattern and backtest result. Never reports a negative gain."""
    if forecast.model_name == BASELINE:
        return (f"Demand is {pattern}; no candidate model beat the naive baseline in backtesting, "
                "so the naive mean is used.")
    margin = " (a small margin)" if forecast.improvement_pct < TIE_TOLERANCE * 100 else ""
    return (f"Demand is {pattern}; model '{forecast.model_name}' beat the naive baseline by "
            f"{forecast.improvement_pct:.1f}%{margin} in backtesting.")


def _action(plan: Plan, as_of: date) -> str:
    qty = f"{plan.order_qty:,}"
    when = _day(plan.order_by_date or as_of)
    if plan.urgency == "Critical":
        if plan.order_qty:
            return f"Order {qty} units now ({as_of.isoformat()})."
        return f"Chase the open order today ({as_of.isoformat()}); no extra units are needed (0 units)."
    if plan.urgency == "High":
        if not plan.order_qty:
            return f"No units to order as of {as_of.isoformat()} (0 units); forecast demand is zero."
        return f"Order {qty} units by {when}."
    if plan.urgency == "Watch":
        return f"Plan an order of {qty} units by {when}."
    if plan.order_by_date is None:
        return f"No order needed as of {as_of.isoformat()} ({qty} units)."
    return f"No order needed yet; next order point is {when} (top-up today would be {qty} units)."


def explain(*, pattern: str, forecast: ForecastResult, plan: Plan, lead_time: int,
            as_of: date, dead_stock: bool, sold_60d: float) -> str:
    """Explanation for a forecast SKU. Dead stock applies unless urgency is Critical or High."""
    key = plan.urgency
    if dead_stock and plan.urgency not in ("Critical", "High"):
        key = "Dead stock"
    text = TEMPLATES[key].format(
        action=_action(plan, as_of), evidence=model_evidence(pattern, forecast),
        cover=_cover(plan.days_of_cover), lead=lead_time, stockout=_day(plan.stockout_date),
        rate=_number(forecast.daily_rate), rop=_number(plan.reorder_point),
        position=_number(plan.inventory_position), qty=f"{plan.order_qty:,}",
        as_of=as_of.isoformat(), sold=_number(sold_60d),
    )
    if pattern in ("Intermittent", "Lumpy"):
        text += " Safety stock is approximate for this demand pattern."
    return text


def explain_insufficient(*, pattern: str, history: int, minimum: int, units: float, as_of: date) -> str:
    """Explanation for a SKU with too little history to forecast."""
    return TEMPLATES["Insufficient history"].format(
        pattern=pattern, history=history, minimum=minimum, units=_number(units), as_of=as_of.isoformat())
