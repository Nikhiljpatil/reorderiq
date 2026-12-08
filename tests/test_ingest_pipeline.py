"""Ingest edge cases, sanitising, and the whole pipeline on the demo data."""
from pathlib import Path

import pandas as pd
import pytest

from reorderiq import ingest
from reorderiq.export import safe_csv
from ui.analysis import run_analysis
from ui.safe import chart_text, md

DATA = Path(__file__).resolve().parent.parent / "data"
MAP = {"date": "date", "sku": "sku", "quantity": "quantity"}
DEFAULTS = {"lead_time_days": 7, "moq": 1, "on_order": 0}


@pytest.mark.parametrize("content, message", [
    (b"", "empty"),
    (b"date,sku,quantity\n", "no readable data rows"),
    (b"date,sku\n2026-01-01,a\n", "Missing required"),
    (b"x" * (ingest.MAX_BYTES + 1), "5 MB"),
    (b"\x00\x01binary", "text CSV"),
    (b"date,sku,quantity\nfoo,a,1\n", "No valid sales rows"),
])
def test_bad_files_give_clear_errors(content, message):
    with pytest.raises(ingest.IngestError, match=message):
        ingest.load_sales(content, MAP)


def test_row_limit():
    with pytest.raises(ingest.IngestError, match="rows"):
        ingest.load_sales(b"date,sku,quantity\n" + b"2026-01-01,a,1\n" * (ingest.MAX_ROWS + 1), MAP)


def test_one_row_file():
    frame, report = ingest.load_sales(b"date,sku,quantity\n2026-01-01,a,1\n", MAP)
    assert len(frame) == 1 and report.rows_accepted == 1


def test_rejections_and_duplicates():
    content = (b"date,sku,quantity\n2026-01-01, a ,2\n2026-01-01,a,3\n2026-01-02,a,-1\n"
               b"bad,a,1\n2026-01-03,a,many\n2026-01-04,,1\n")
    frame, report = ingest.load_sales(content, MAP)
    assert frame["quantity"].tolist() == [5]
    assert report.rows_read == 6 and report.duplicates_merged == 1
    assert sum(report.rejected.values()) == 4


def test_day_first_dates():
    frame, _ = ingest.load_sales(b"date,sku,quantity\n05/01/2026,a,1\n13/01/2026,a,1\n", MAP)
    assert frame["date"].dt.month.tolist() == [1, 1]


def test_suggest_mapping_is_case_insensitive():
    assert ingest.suggest_mapping(["InvoiceDate", "StockCode", "Quantity", "UnitPrice"]) == {
        "date": "InvoiceDate", "sku": "StockCode", "quantity": "Quantity", "price": "UnitPrice"}


def test_items_defaults():
    items, report = ingest.load_items(b"sku,stock_on_hand,unit_cost\na,5,2\nb,-1,2\n", DEFAULTS)
    assert items.loc[0, ["lead_time_days", "moq", "on_order"]].tolist() == [7, 1, 0]
    assert report.rows_accepted == 1


@pytest.mark.parametrize("nasty", ["[x](http://evil)", "<img src=x>"])
def test_user_text_is_neutralised(nasty):
    escaped = md(nasty)
    assert "](" not in escaped and "://" not in escaped
    assert "<img" not in escaped.replace("\\<", "")
    assert "<" not in chart_text(nasty)


def test_hostile_skus_run_and_export():
    dates = pd.date_range("2026-01-01", periods=40)
    sales = pd.DataFrame({"date": list(dates) * 2, "sku": ["=1+1"] * 40 + ["<img src=x>"] * 40,
                          "quantity": 3.0, "price": 1.0})
    items = pd.DataFrame({"sku": ["=1+1", "<img src=x>"], "stock_on_hand": 1.0, "unit_cost": 1.0,
                          "lead_time_days": 5, "moq": 1, "on_order": 0.0})
    result = run_analysis(sales, items, service_level=0.95, review_days=7)
    assert "'=1+1" in safe_csv(result.table).decode()


def test_demo_data_end_to_end():
    sales_bytes = (DATA / "demo_sales.csv").read_bytes()
    sales, _ = ingest.load_sales(sales_bytes, ingest.suggest_mapping(ingest.read_columns(sales_bytes)))
    items, _ = ingest.load_items((DATA / "demo_items.csv").read_bytes(), DEFAULTS)
    result = run_analysis(sales, items, service_level=0.95, review_days=7)
    assert set(result.table["Urgency"]) == {"Critical", "High", "Watch", "OK", "Insufficient history"}
    assert (result.table["Dead stock"] == "Yes").any()
    assert result.matrix.to_numpy().sum() == len(result.details)
    assert result.table["Explanation"].str.len().min() > 0
    assert safe_csv(result.table).startswith(b"SKU,Urgency")


@pytest.mark.parametrize("text, expected", [
    ("2026-01-05", "2026-01-05"),
    ("2026-01-05T10:30:00Z", "2026-01-05"),
    ("13/01/2026 10:30", "2026-01-13"),         # day-first with a clock time
    ("12/13/2010 08:26", "2010-12-13"),         # month-first (only reading that fits), UCI style
    ("05/01/2026 9:05 PM", "2026-01-05"),       # ambiguous: day-first wins, am/pm ignored
    ("13.01.2026", "2026-01-13"),
    ("13 Jan 2026", "2026-01-13"),
    ("January 13, 2026", "2026-01-13"),
    ("20260113", "2026-01-13"),
])
def test_common_date_formats(text, expected):
    csv = f'date,sku,quantity\n"{text}",a,1\n'.encode()
    frame, _ = ingest.load_sales(csv, MAP)
    assert frame["date"].iloc[0].date().isoformat() == expected


@pytest.mark.parametrize("separator", [";", "\t", "|"])
def test_other_delimiters(separator):
    csv = separator.join(["date", "sku", "quantity"]) + "\n" + separator.join(["2026-01-05", "a", "2"]) + "\n"
    frame, _ = ingest.load_sales(csv.encode(), MAP)
    assert frame["quantity"].tolist() == [2.0]


def test_trailing_comma_on_every_row():
    frame, report = ingest.load_sales(b"date,sku,quantity\n2026-01-05,a,1,\n2026-01-06,a,2,\n", MAP)
    assert frame["quantity"].tolist() == [1.0, 2.0] and not report.rejected


def test_bom_and_dates_with_mixed_junk():
    content = b"\xef\xbb\xbfdate,sku,quantity\n2026-01-05,a,1\nnot a date,a,2\n"
    frame, report = ingest.load_sales(content, MAP)
    assert len(frame) == 1 and report.rejected == {"unparseable date": 1}


def test_custom_export_end_to_end():
    """A retail-style export (own headers, semicolons, times in dates) goes through the whole pipeline."""
    days = pd.date_range("2026-01-01", periods=60)
    lines = ["InvoiceDate;StockCode;Qty;UnitPrice"]
    lines += [f"{d.strftime('%d/%m/%Y')} 10:30;P1;{3 + i % 4};2.5" for i, d in enumerate(days)]
    sales_bytes = "\n".join(lines).encode()
    mapping = ingest.suggest_mapping(ingest.read_columns(sales_bytes))
    sales, report = ingest.load_sales(sales_bytes, mapping)
    items, _ = ingest.load_items(b"sku,stock_on_hand,unit_cost\nP1,10,1.5\n", DEFAULTS)
    result = run_analysis(sales, items, service_level=0.95, review_days=7)
    assert report.rows_accepted == 60 and len(result.table) == 1
    assert result.as_of.isoformat() == "2026-03-01"


def test_zero_demand_sku_has_blank_cover_and_no_order():
    dates = pd.date_range("2026-01-01", periods=120)
    sales = pd.DataFrame({"date": dates[:30], "sku": "z", "quantity": 2.0, "price": 1.0})
    sales = pd.concat([sales, pd.DataFrame({"date": dates, "sku": "busy", "quantity": 1.0, "price": 1.0})])
    items = pd.DataFrame({"sku": ["z", "busy"], "stock_on_hand": [0.0, 5.0], "unit_cost": 1.0,
                          "lead_time_days": 5, "moq": 1, "on_order": 0.0})
    result = run_analysis(sales, items, service_level=0.95, review_days=7)
    row = result.table[result.table["SKU"] == "z"].iloc[0]
    assert row["Order qty"] == 0 and pd.isna(row["Days of cover"])
    assert b"inf" not in safe_csv(result.table)
