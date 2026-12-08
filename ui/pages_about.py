"""About and assumptions."""
from __future__ import annotations

import streamlit as st

from ui.common import DEMO_NOTICE

ABOUT = """
### How it works
1. Sales are summed per day and zero-filled from each SKU's first sale to the **as-of date**
   (the latest date in the sales data unless you override it).
2. Demand is classed as Smooth, Erratic, Intermittent or Lumpy (Syntetos-Boylan).
3. Up to four models are backtested. The best one must beat a naive mean, or the naive mean is used.
4. Safety stock, reorder point and order quantity are calculated, and explained from those numbers.

### Accepted files
- CSV in UTF-8, separated by commas, semicolons, tabs or pipes; up to 5 MB and 200,000 rows
- Dates such as 2026-01-31, 31/01/2026, 01/31/2026, 31.01.2026, 31 Jan 2026 or 20260131. A clock time is ignored.
  One format is used per file; if day-first and month-first both fit, day-first is used.

### Formulas
- safety stock = z × σ(daily demand, last 90 days) × √(L + R)
- reorder point = d × L + safety stock; order-up-to = d × (L + R) + safety stock
- order quantity = max(0, order-up-to − (stock + on order)), rounded up to a multiple of MOQ

### Thresholds
- Pattern: ADI cut-off 1.32, CV² cut-off 0.49
- ABC (value, last 180 days): A up to 80% cumulative share, B up to 95%, C the rest
- XYZ (CV of weekly demand): X ≤ 0.5, Y ≤ 1.0, Z above
- Dead stock: no sales in 60 days with stock held, or more than 180 days of cover
- Urgency: **Critical** if cover < lead time; **High** if inventory position ≤ reorder point;
  **Watch** if within 7 days of demand above it; otherwise **OK**
- At least 28 days of history to forecast; at most 200 SKUs, 200,000 rows, 5 MB per file

### Dashboard figures
- **Dead-stock value:** stock on hand × unit cost, summed over dead-stock SKUs
- **Units at risk (estimate):** forecast demand during the lead time that current stock cannot cover,
  max(0, d × L − stock), summed over SKUs. Stock already on order is ignored because its arrival
  date is unknown.

### Limitations
- Sales data understates demand when an item is out of stock (lost sales are invisible).
- Normal-distribution safety stock is a poor fit for Intermittent and Lumpy SKUs; it is marked approximate.
- No promotions, trends, multiple warehouses or supplier variability.
"""


def render() -> None:
    """Draw the page."""
    st.title("About and assumptions")
    st.markdown(ABOUT)
    st.markdown("### Demo data")
    st.markdown(DEMO_NOTICE + " It is not real business data.")
