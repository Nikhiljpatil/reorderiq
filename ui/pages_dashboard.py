"""Dashboard: KPIs, filtered action list, ABC-XYZ matrix and CSV download."""
from __future__ import annotations

import streamlit as st

from reorderiq.export import safe_csv
from ui.common import URGENCY_LABELS, current_analysis
from ui.safe import md


def render() -> None:
    """Draw the page."""
    st.title("Dashboard")
    analysis = current_analysis()
    if analysis is None:
        return

    kpis = analysis.kpis
    values = (
        ("SKUs analysed", f"{kpis['analysed']:,}", "SKUs with an items row and enough history to forecast."),
        ("🔴 Critical", f"{kpis['critical']:,}", "Stock will run out before an order placed today can arrive."),
        ("🟠 High", f"{kpis['high']:,}", "Inventory position is at or below the reorder point."),
        ("Dead-stock value", f"{kpis['dead_value']:,.0f}",
         "Stock on hand × unit cost for dead-stock SKUs, in the currency of your file."),
        ("Units at risk (estimate)", f"{kpis['units_at_risk']:,.0f}",
         "max(0, forecast per day × lead time − stock), summed over SKUs."),
    )
    for holder, (label, value, hint) in zip(st.columns(5), values):
        holder.metric(label, value, help=hint)

    st.subheader("Action list")
    left, right = st.columns(2)
    urgencies = left.multiselect(
        "Filter by urgency", list(URGENCY_LABELS),
        format_func=URGENCY_LABELS.get, key="urgency_filter",
        help="Critical = order immediately (stock runs out before delivery); "
             "High = at or below the reorder point; Watch = close to it; OK = fine."
    )
    classes = right.multiselect(
        "Filter by ABC class", ["A", "B", "C"], key="abc_filter",
        help="ABC class by sales value: A = top 80%, B = up to 95%, C = the rest."
    )
    table = analysis.table
    if urgencies:
        table = table[table["Urgency"].isin(urgencies)]
    if classes:
        table = table[table["ABC"].isin(classes)]

    if table.empty:
        st.info("No SKUs match. Clear the filters, or check that SKUs in both files match.")
    else:
        shown = table.assign(Urgency=table["Urgency"].map(URGENCY_LABELS))
        st.dataframe(shown, hide_index=True)
        st.download_button("Download action list (CSV)", data=safe_csv(table),
                           file_name="reorderiq_action_list.csv", mime="text/csv", key="download")
        st.caption("The download contains the rows currently shown.")
        with st.expander(f"Explanations ({len(table)})"):
            for row in table.itertuples(index=False):
                st.markdown(f"**{URGENCY_LABELS[row.Urgency]} · {md(row.SKU)}**  \n{md(row.Explanation)}")

    st.subheader("ABC-XYZ matrix (number of SKUs)")
    st.table(analysis.matrix.rename(index=lambda a: f"ABC {a}", columns=lambda x: f"XYZ {x}"))
    st.caption("ABC ranks sales value; XYZ ranks weekly demand variability (X steadiest).")
