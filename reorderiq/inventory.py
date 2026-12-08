"""Safety stock, reorder point, order quantity, dates and urgency."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

from scipy.stats import norm

SIGMA_WINDOW_DAYS = 90
WATCH_DAYS = 7
MAX_DATE_OFFSET_DAYS = 36_500
URGENCY_ORDER = ("Critical", "High", "Watch", "OK", "Insufficient history")


@dataclass
class Plan:
    """Reorder numbers for one SKU."""

    safety_stock: float
    reorder_point: float
    inventory_position: float
    order_up_to: float
    order_qty: int
    days_of_cover: float
    stockout_date: date | None
    order_by_date: date | None
    urgency: str


def round_to_moq(raw_qty: float, moq: int) -> int:
    """Round up to a multiple of the MOQ; zero stays zero."""
    if raw_qty <= 1e-9:
        return 0
    return int(math.ceil(raw_qty / moq - 1e-9) * moq)


def urgency_level(days_of_cover: float, lead_time: int, position: float,
                  reorder_point: float, daily_rate: float) -> str:
    """Critical > High > Watch > OK."""
    if days_of_cover < lead_time:
        return "Critical"
    if position <= reorder_point:
        return "High"
    if daily_rate > 0 and position <= reorder_point + WATCH_DAYS * daily_rate:
        return "Watch"
    return "OK"


def _add_days(start: date, days: float) -> date | None:
    if not math.isfinite(days) or days > MAX_DATE_OFFSET_DAYS:
        return None
    return start + timedelta(days=int(days))


def make_plan(*, daily_rate: float, sigma_d: float, lead_time: int, review_days: int,
              service_level: float, stock: float, on_order: float, moq: int, as_of: date) -> Plan:
    """Apply the reorder formulas for one SKU. service_level is a fraction, e.g. 0.95."""
    z = float(norm.ppf(service_level))
    safety = z * sigma_d * math.sqrt(lead_time + review_days)
    reorder_point = daily_rate * lead_time + safety
    position = stock + on_order
    order_up_to = daily_rate * (lead_time + review_days) + safety
    cover = stock / daily_rate if daily_rate > 0 else math.inf
    order_by = None
    if daily_rate > 0:
        order_by = _add_days(as_of, max(0.0, (position - reorder_point) / daily_rate))
    return Plan(
        safety_stock=safety,
        reorder_point=reorder_point,
        inventory_position=position,
        order_up_to=order_up_to,
        order_qty=round_to_moq(max(0.0, order_up_to - position), moq),
        days_of_cover=cover,
        stockout_date=_add_days(as_of, cover),
        order_by_date=order_by,
        urgency=urgency_level(cover, lead_time, position, reorder_point, daily_rate),
    )
