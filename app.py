"""ReorderIQ Streamlit entry point."""
from __future__ import annotations

import streamlit as st

from ui import pages_about, pages_dashboard, pages_item_detail, pages_start

PAGES = ("Start / Upload", "Dashboard", "Item detail", "About and assumptions")
SERVICE_LEVELS = (0.90, 0.95, 0.975, 0.99)


def main() -> None:
    """Draw the sidebar and the chosen page."""
    st.set_page_config(page_title="ReorderIQ", page_icon="📦", layout="wide")
    with st.sidebar:
        page = st.radio("Page", PAGES, key="page")
        st.header("Settings")
        service = st.selectbox(
            "Service level", SERVICE_LEVELS, index=1,
            format_func=lambda v: f"{v * 100:g}%", key="service_level",
            help="Target probability of covering demand during the lead time plus the review "
                 "period. Higher service levels mean more safety stock."
        )
        lead = st.number_input(
            "Default lead time (days)", 1, 365, 7, key="default_lead",
            help="Typical days between placing an order and receiving the delivery."
        )
        review = st.number_input(
            "Review period (days)", 1, 90, 7, key="review_days",
            help="Days between successive order reviews."
        )
        as_of = None
        if st.checkbox("Override as-of date", key="override",
                       help="Set a custom as-of date instead of using the latest sales date."):
            analysis = st.session_state.get("analysis")
            default = analysis.date_range[1] if analysis else "today"
            as_of = st.date_input(
                "As-of date", value=default, key="as_of",
                help="Sales on or before this date are included in the analysis.",
            )
    settings = {"service_level": service, "default_lead": int(lead), "review_days": int(review),
                "as_of": as_of}

    if page == PAGES[0]:
        pages_start.render(settings)
        return
    pages_start.refresh(settings)
    if page == PAGES[1]:
        pages_dashboard.render()
    elif page == PAGES[2]:
        pages_item_detail.render()
    else:
        pages_about.render()


main()
