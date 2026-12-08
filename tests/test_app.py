"""Streamlit smoke test. Skipped when Streamlit or Plotly is not installed."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_demo_flow_through_every_page():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.button(key="load_demo").click().run()
    assert not app.exception and not app.error
    for page in ("Dashboard", "Item detail", "About and assumptions"):
        app.radio(key="page").set_value(page).run()
        assert not app.exception and not app.error, page
    app.radio(key="page").set_value("Dashboard").run()
    app.multiselect(key="urgency_filter").set_value(["Critical"]).run()
    assert not app.exception
