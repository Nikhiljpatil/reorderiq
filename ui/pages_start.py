"""Start / Upload page and the code that runs an analysis."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path

import streamlit as st

from reorderiq import ingest
from ui.analysis import run_analysis
from ui.common import DEMO_NOTICE
from ui.safe import md, plain

DATA = Path(__file__).resolve().parent.parent / "data"
NOT_USED = "(not used)"


def _clear_results() -> None:
    for key in ("analysis", "reports", "signature", "inputs", "source"):
        st.session_state.pop(key, None)


@st.cache_data(show_spinner=False)
def _cached_analysis(sales, items, service_level, review_days, as_of):
    """Run the full pipeline, cached by input content so identical inputs are instant."""
    return run_analysis(
        sales, items, service_level=service_level, review_days=review_days, as_of=as_of
    )


def refresh(settings: dict) -> None:
    """(Re)run the analysis when inputs or sidebar settings have changed."""
    inputs = st.session_state.get("inputs")
    if not inputs:
        return
    signature = (settings["service_level"], settings["default_lead"], settings["review_days"],
                 settings["as_of"])
    if st.session_state.get("signature") == signature:
        return
    bar = st.progress(0.0, text="Analysing SKUs...")
    try:
        sales, sales_report = ingest.load_sales(inputs["sales"], inputs["mapping"])
        items, items_report = ingest.load_items(
            inputs["items"], {"lead_time_days": settings["default_lead"], "moq": 1, "on_order": 0})
        as_of: date | None = settings["as_of"]
        st.session_state["analysis"] = _cached_analysis(
            sales, items, settings["service_level"], settings["review_days"], as_of
        )
        bar.progress(1.0, text="Analysing SKUs...")
        st.session_state["reports"] = (sales_report, items_report)
        st.session_state["signature"] = signature
    except ingest.IngestError as error:
        _clear_results()
        st.error(md(error))
    except Exception:  # never show a stack trace to the user
        _clear_results()
        st.error("The analysis could not be completed. Please check the files and try again.")
    finally:
        bar.empty()


def _show_report(title: str, report: ingest.ValidationReport) -> None:
    with st.expander(title):
        st.markdown(f"Rows read: **{report.rows_read:,}** · accepted: **{report.rows_accepted:,}** · "
                    f"duplicates merged: **{report.duplicates_merged:,}** · SKUs found: "
                    f"**{report.skus_found:,}**")
        for reason, count in report.rejected.items():
            st.markdown(f"- Rejected, {md(reason)}: {count:,}")
        for note in report.notes:
            st.markdown(f"- {md(note)}")


def render(settings: dict) -> None:
    """Draw the page."""
    st.title("ReorderIQ")
    st.markdown("Upload sales history and stock data, or load the demo, to get a prioritised and "
                "explained list of **what to reorder, how much, and by when**.")

    if st.button("Load demo data", key="load_demo", type="primary"):
        _clear_results()
        sales = (DATA / "demo_sales.csv").read_bytes()
        st.session_state["inputs"] = {
            "sales": sales, "items": (DATA / "demo_items.csv").read_bytes(),
            "mapping": ingest.suggest_mapping(ingest.read_columns(sales)),
        }
        st.session_state["source"] = "demo"

    st.subheader("Or upload your own files")
    sales_file = st.file_uploader(
        "Sales CSV (date, sku, quantity, optional price)",
        type=["csv"],
        key="sales_file",
        help="UTF-8 CSV with columns date, sku, quantity and optional price. "
             "Up to 5 MB and 200,000 rows. Separators: comma, semicolon, tab or pipe.",
    )
    items_file = st.file_uploader(
        "Items CSV (sku, stock_on_hand, lead_time_days, unit_cost, optional moq and on_order)",
        type=["csv"],
        key="items_file",
        help="UTF-8 CSV with columns sku, stock_on_hand and unit_cost. "
             "lead_time_days, moq and on_order fall back to the sidebar defaults.",
    )

    mapping: dict[str, str] = {}
    if sales_file is not None:
        try:
            columns = ingest.read_columns(sales_file)
        except ingest.IngestError as error:
            st.error(md(error))
            columns = []
        if columns:
            suggested = ingest.suggest_mapping(columns)
            options = [NOT_USED, *columns]
            # hash() is randomised per Python process, so it cannot be used for a
            # stable widget key; use a deterministic digest of the columns instead.
            column_digest = sha256(repr(columns).encode()).hexdigest()[:24]
            for field, holder in zip(ingest.SALES_FIELDS, st.columns(4)):
                choice = holder.selectbox(
                    f"Column for {field}", options,
                    index=options.index(suggested.get(field, NOT_USED)),
                    format_func=plain,
                    key=f"map_{field}_{column_digest}",
                    help=f"Choose the column that contains the {field} of each sales row.",
                )
                if choice != NOT_USED:
                    mapping[field] = choice

    if st.button("Run analysis", key="run"):
        missing = [name for name, file in (("sales CSV", sales_file), ("items CSV", items_file))
                   if file is None]
        if missing:
            st.error(f"Please upload the {', '.join(missing)}.")
        else:
            _clear_results()
            st.session_state["inputs"] = {
                "sales": sales_file.getvalue(), "items": items_file.getvalue(), "mapping": mapping,
            }
            st.session_state["source"] = "upload"

    refresh(settings)
    analysis = st.session_state.get("analysis")
    if analysis is None:
        return

    if st.session_state.get("source") == "demo":
        st.warning(DEMO_NOTICE)
    st.success("Analysis ready. Open the Dashboard from the sidebar.")
    st.subheader("Validation report")
    st.markdown(f"Sales date range: {analysis.date_range[0]} to {analysis.date_range[1]} · "
                f"as-of date: {analysis.as_of}")
    sales_report, items_report = st.session_state["reports"]
    _show_report("Sales file", sales_report)
    _show_report("Items file", items_report)
    with st.expander("SKUs skipped or excluded"):
        for reason, skus in analysis.skipped.items():
            st.markdown(f"**{reason}:** {len(skus)}")
            if skus:
                st.markdown(", ".join(md(s) for s in skus[:50]) + (" …" if len(skus) > 50 else ""))
