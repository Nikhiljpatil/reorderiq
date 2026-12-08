"""Runs the whole pipeline. No Streamlit imports, so it can be tested directly."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from reorderiq import classify, explain, forecast, ingest, inventory

TABLE_COLUMNS = [
    "SKU", "Urgency", "ABC", "XYZ", "Pattern", "Order qty", "Order by", "Days of cover",
    "Stock", "On order", "Reorder point", "Safety stock", "Safety stock note",
    "Forecast per day", "Model", "Dead stock", "Explanation",
]


@dataclass
class Analysis:
    """Everything the pages need."""

    table: pd.DataFrame
    details: dict[str, dict]
    kpis: dict[str, float]
    matrix: pd.DataFrame
    as_of: date
    date_range: tuple[date, date]
    skipped: dict[str, list[str]]


def _abc_values(
    sales: pd.DataFrame,
    item_rows: dict[str, dict],
    selected: list[str],
    as_of_ts: pd.Timestamp,
) -> dict[str, float]:
    """Sales value per SKU over the ABC window, using item unit cost when price is missing."""
    window_start = as_of_ts - pd.Timedelta(days=classify.ABC_WINDOW_DAYS - 1)
    recent = sales[(sales["date"] >= window_start) & (sales["date"] <= as_of_ts)]
    unit_cost = recent["sku"].map({s: r["unit_cost"] for s, r in item_rows.items()})
    value = (recent["quantity"] * recent["price"].fillna(unit_cost)).fillna(0.0)
    totals = value.groupby(recent["sku"]).sum().to_dict()
    return {sku: float(totals.get(sku, 0.0)) for sku in selected}


def _sku_info(
    sku: str,
    series: pd.Series,
    pattern: str,
    adi: float,
    cv2: float,
    abc_class: str,
    xyz_class: str,
) -> dict:
    """Fresh per-SKU result container."""
    return {
        "series": series,
        "pattern": pattern,
        "adi": adi,
        "cv2": cv2,
        "abc": abc_class,
        "xyz": xyz_class,
        "forecast": None,
        "plan": None,
        "item": None,
        "dead": False,
        "explanation": "",
    }


def _plan_row(
    sku: str,
    info: dict,
    service_level: float,
    review_days: int,
    as_of_day: date,
) -> dict:
    """Compute the reorder plan, dead-stock flag, explanation and table row for one SKU."""
    item = info["item"]
    lead = int(item["lead_time_days"])
    plan = inventory.make_plan(
        daily_rate=info["forecast"].daily_rate,
        sigma_d=float(np.std(info["series"].to_numpy()[-inventory.SIGMA_WINDOW_DAYS:])),
        lead_time=lead,
        review_days=review_days,
        service_level=service_level,
        stock=float(item["stock_on_hand"]),
        on_order=float(item["on_order"]),
        moq=int(item["moq"]),
        as_of=as_of_day,
    )
    dead = classify.is_dead_stock(
        info["series"].to_numpy(), item["stock_on_hand"], plan.days_of_cover
    )
    info.update(plan=plan, dead=dead)
    info["explanation"] = explain.explain(
        pattern=info["pattern"],
        forecast=info["forecast"],
        plan=plan,
        lead_time=lead,
        as_of=as_of_day,
        dead_stock=dead,
        sold_60d=float(info["series"].to_numpy()[-classify.DEAD_NO_SALE_DAYS:].sum()),
    )
    approximate = info["pattern"] in ("Intermittent", "Lumpy")
    cover = plan.days_of_cover
    return {
        "SKU": sku,
        "Urgency": plan.urgency,
        "Order qty": plan.order_qty,
        "Order by": plan.order_by_date.isoformat() if plan.order_by_date else "",
        "Days of cover": round(cover, 1) if math.isfinite(cover) else float("nan"),
        "Reorder point": round(plan.reorder_point, 1),
        "Safety stock": round(plan.safety_stock, 1),
        "Safety stock note": "approximate" if approximate else "",
        "Forecast per day": round(info["forecast"].daily_rate, 2),
        "Model": info["forecast"].model_name,
        "Dead stock": "Yes" if dead else "No",
        "Explanation": info["explanation"],
    }


def run_analysis(sales: pd.DataFrame, items: pd.DataFrame, *, service_level: float, review_days: int,
                 as_of: date | None = None, progress: Callable[[float], None] | None = None) -> Analysis:
    """Classify, forecast and plan every SKU. as_of defaults to the latest sales date."""
    as_of_ts = pd.Timestamp(as_of) if as_of else sales["date"].max()
    daily = ingest.to_daily(sales, as_of_ts)
    if not daily:
        raise ingest.IngestError("No sales on or before the as-of date. Choose a later date.")
    as_of_day = as_of_ts.date()

    # Highest-volume SKUs are processed first; the rest are reported, not silently dropped.
    ranked = sorted(daily, key=lambda s: (-float(daily[s].sum()), s))
    selected = ranked[:ingest.MAX_SKUS]
    item_rows = items.set_index("sku").to_dict("index")

    abc = classify.abc_classes(_abc_values(sales, item_rows, selected, as_of_ts))

    rows: list[dict] = []
    details: dict[str, dict] = {}
    short: list[str] = []
    dead_value = units_at_risk = 0.0
    forecast_count = 0

    for number, sku in enumerate(selected, start=1):
        if progress:
            progress(number / len(selected))
        series = daily[sku]
        demand = series.to_numpy()
        adi, cv2 = classify.adi_cv2(demand)
        pattern = classify.demand_pattern(adi, cv2)
        info = _sku_info(
            sku, series, pattern, adi, cv2, abc[sku], classify.xyz_class(demand)
        )
        info["item"] = item_rows.get(sku)
        details[sku] = info
        enough = len(demand) >= ingest.MIN_HISTORY_DAYS
        result = forecast.forecast_sku(demand, pattern) if enough else None
        info["forecast"] = result
        if not enough:
            short.append(sku)

        item = info["item"]
        if item is None:
            info["explanation"] = "Not in the items file, so no reorder recommendation is made."
            continue
        row = {
            "SKU": sku, "ABC": info["abc"], "XYZ": info["xyz"], "Pattern": pattern,
            "Stock": item["stock_on_hand"], "On order": item["on_order"],
        }
        if result is None:
            info["explanation"] = explain.explain_insufficient(
                pattern=pattern, history=len(demand), minimum=ingest.MIN_HISTORY_DAYS,
                units=float(demand.sum()), as_of=as_of_day)
            rows.append({**row, "Urgency": "Insufficient history", "Order qty": 0,
                         "Dead stock": "No", "Explanation": info["explanation"]})
            continue

        forecast_count += 1
        rows.append({**row, **_plan_row(sku, info, service_level, review_days, as_of_day)})
        if info["dead"]:
            dead_value += item["stock_on_hand"] * item["unit_cost"]
        units_at_risk += max(
            0.0,
            info["forecast"].daily_rate * int(item["lead_time_days"]) - item["stock_on_hand"],
        )

    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    if not table.empty:
        table["_rank"] = table["Urgency"].map({u: i for i, u in enumerate(inventory.URGENCY_ORDER)})
        table = table.sort_values(["_rank", "Days of cover", "SKU"], na_position="last")
        table = table.drop(columns="_rank").reset_index(drop=True)
        table[["Order by", "Safety stock note", "Model"]] = (
            table[["Order by", "Safety stock note", "Model"]].fillna(""))

    matrix = pd.DataFrame(0, index=["A", "B", "C"], columns=["X", "Y", "Z"])
    for info in details.values():
        matrix.loc[info["abc"], info["xyz"]] += 1

    return Analysis(
        table=table, details=details, matrix=matrix, as_of=as_of_day,
        date_range=(sales["date"].min().date(), sales["date"].max().date()),
        kpis={
            "analysed": forecast_count,
            "critical": int((table["Urgency"] == "Critical").sum()),
            "high": int((table["Urgency"] == "High").sum()),
            "dead_value": float(dead_value),
            "units_at_risk": float(units_at_risk),
        },
        skipped={
            "Insufficient history (under 28 days)": short,
            "Over the 200-SKU cap": ranked[ingest.MAX_SKUS:],
            "No sales on or before the as-of date": sorted(set(sales["sku"]) - set(daily)),
            "In sales but not in items": sorted(s for s in selected if s not in item_rows),
            "In items but no sales history": sorted(set(item_rows) - set(sales["sku"])),
        },
    )
