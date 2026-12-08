"""Item detail: history and forecast chart, model comparison and explanation."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reorderiq.forecast import BASELINE
from ui.common import URGENCY_LABELS, current_analysis
from ui.safe import chart_text, md, plain

HISTORY_DAYS = 180
FORECAST_DAYS = 28


def _chart(sku: str, info: dict) -> go.Figure:
    history = info["series"].iloc[-HISTORY_DAYS:]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=history.index, y=history.to_numpy(), name="Daily sales", mode="lines"))
    result = info["forecast"]
    if result:
        dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=FORECAST_DAYS)
        pattern = result.weekly_pattern or [result.daily_rate]
        figure.add_trace(go.Scatter(x=dates, y=np.resize(pattern, FORECAST_DAYS), name="Forecast",
                                    mode="lines", line={"dash": "dash"}))
    figure.update_layout(title=f"Daily demand and forecast: {chart_text(sku)}",
                         xaxis_title="Date", yaxis_title="Units per day")
    return figure


def render() -> None:
    """Draw the page."""
    st.title("Item detail")
    analysis = current_analysis()
    if analysis is None:
        return

    order = [s for s in analysis.table["SKU"]]
    order += sorted(set(analysis.details) - set(order))
    sku = st.selectbox(
        "Choose a SKU", order, format_func=plain, key="sku_picker",
        help="Pick a SKU to see its demand history, forecast, reorder plan and explanation.",
    )
    info = analysis.details[sku]
    plan, result = info["plan"], info["forecast"]

    if plan:
        st.subheader(URGENCY_LABELS[plan.urgency] + (" · dead-stock flag" if info["dead"] else ""))
    st.markdown(md(info["explanation"]))
    st.plotly_chart(_chart(sku, info))
    history_days = len(info["series"])
    st.caption(
        "Chart: daily unit sales (solid line) and the 28-day forecast (dashed line) from the "
        f"selected backtest model. The chart shows the last {min(HISTORY_DAYS, history_days)} "
        "days of history; days with no sales are shown as zero. "
        "Use the explanation below the urgency badge for how the order quantities were derived."
    )

    adi = "infinite" if math.isinf(info["adi"]) else f"{info['adi']:.2f}"
    st.markdown(f"Pattern: **{info['pattern']}** (ADI {adi}, CV² {info['cv2']:.2f}) · "
                f"class **{info['abc']}{info['xyz']}**")

    if plan:
        numbers = (
            ("Order quantity", f"{plan.order_qty:,}"),
            ("Reorder point", f"{plan.reorder_point:,.1f}"),
            ("Safety stock" + (" (approximate)" if info["pattern"] in ("Intermittent", "Lumpy") else ""),
             f"{plan.safety_stock:,.1f}"),
            ("Inventory position", f"{plan.inventory_position:,.0f}"),
            ("Days of cover", f"{plan.days_of_cover:,.1f}" if math.isfinite(plan.days_of_cover) else "Unlimited"),
            ("Forecast per day", f"{result.daily_rate:,.2f}"),
        )
        for index in range(0, len(numbers), 3):
            for holder, (label, value) in zip(st.columns(3), numbers[index:index + 3]):
                holder.metric(label, value)
        st.markdown(f"Stock-out date: {plan.stockout_date or 'none'} · order by: {plan.order_by_date or 'none'}")

    if result:
        st.subheader("Model comparison (backtest)")
        st.table(pd.DataFrame([
            {"Model": name, "Error (lower is better)": f"{score:,.2f}",
             "Result": "✅ Selected" if name == result.model_name else ""}
            for name, score in result.scores.items()
        ]).set_index("Model"))
        st.caption(f"Error is the mean absolute error of 7-day totals on held-out days. "
                   f"{BASELINE} is the benchmark each model must beat.")
    else:
        st.info(md(f"No forecast for {sku}: it needs at least 28 days of history."))
