"""CSV ingest and validation. Nothing is written to disk or logged."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 200_000
MAX_SKUS = 200
MIN_HISTORY_DAYS = 28
MAX_SKU_LENGTH = 64
MAX_NUMBER = 1e12
SALES_FIELDS = ("date", "sku", "quantity", "price")
REQUIRED_SALES_FIELDS = ("date", "sku", "quantity")
DATE_FORMATS = ("ISO8601", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d.%m.%Y", "%Y%m%d",
                "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y")
DELIMITERS = (",", ";", "\t", "|")
# A trailing clock time (24h or am/pm, optional seconds and zone) is ignored: the grain is daily.
_TIME_PART = re.compile(r"[T ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:[AaPp][Mm])?\s*(?:Z|[+-]\d{2}:?\d{2})?$")
ALIASES = {
    "date": ("date", "invoicedate", "orderdate", "saledate"),
    "sku": ("sku", "stockcode", "item", "itemcode", "product", "productcode"),
    "quantity": ("quantity", "qty", "units", "unitssold"),
    "price": ("price", "unitprice", "sellingprice"),
}


class IngestError(ValueError):
    """A problem with an input file, with a message that is safe to show."""


@dataclass
class ValidationReport:
    """Counts shown to the user after loading a file."""

    rows_read: int = 0
    rows_accepted: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    duplicates_merged: int = 0
    skus_found: int = 0
    notes: list[str] = field(default_factory=list)

    def reject(self, reason: str, count: int) -> None:
        if count:
            self.rejected[reason] = self.rejected.get(reason, 0) + int(count)


def _read_bytes(file: Any) -> bytes:
    """Read at most MAX_BYTES + 1 bytes and enforce the type and size limits."""
    name = str(getattr(file, "name", "") or "")
    if name and not name.lower().endswith(".csv"):
        raise IngestError("Only .csv files are accepted.")
    if isinstance(file, (bytes, bytearray)):
        data = bytes(file)
    else:
        if hasattr(file, "seek"):
            file.seek(0)
        data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise IngestError("The file is larger than the 5 MB limit.")
    if not data.strip():
        raise IngestError("The file is empty.")
    if b"\x00" in data:
        raise IngestError("This does not look like a text CSV file.")
    return data


def _delimiter(data: bytes) -> str:
    """Pick the separator that occurs most in the header line (comma wins ties)."""
    head = data[:65536].decode("utf-8-sig", errors="ignore")
    first = next((line for line in head.splitlines() if line.strip()), "")
    counts = {d: first.count(d) for d in DELIMITERS}
    best = max(DELIMITERS, key=lambda d: counts[d])
    return best if counts[best] else ","


def _read_csv(file: Any) -> tuple[pd.DataFrame, int]:
    """Parse a CSV as text. Returns the frame and the number of malformed lines."""
    data = _read_bytes(file)
    bad: list[int] = []

    def skip_bad(_: list[str]) -> None:
        bad.append(1)

    try:
        frame = pd.read_csv(
            io.BytesIO(data), dtype=str, keep_default_na=False, engine="python", sep=_delimiter(data),
            index_col=False, encoding="utf-8-sig", on_bad_lines=skip_bad, nrows=MAX_ROWS + 1,
        )
    except UnicodeDecodeError:
        raise IngestError("The file is not UTF-8 text. Save it as 'CSV UTF-8' and retry.") from None
    except Exception:
        raise IngestError("The file could not be read as a CSV. Check quotes and separators.") from None
    if len(frame) + len(bad) > MAX_ROWS:
        raise IngestError(f"The file has more than {MAX_ROWS:,} rows.")
    if frame.empty:
        raise IngestError("The file has a header but no readable data rows.")
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame.fillna(""), len(bad)


def read_columns(file: Any) -> list[str]:
    """Return the column names of a CSV, for the column-mapping widgets."""
    return list(_read_csv(file)[0].columns)


def _normalise(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def suggest_mapping(columns: list[str]) -> dict[str, str]:
    """Auto-map columns to sales fields by case-insensitive name match."""
    lookup = {_normalise(c): c for c in columns}
    mapping: dict[str, str] = {}
    for target, aliases in ALIASES.items():
        for alias in aliases:
            if alias in lookup:
                mapping[target] = lookup[alias]
                break
    return mapping


def _parse_dates(text: pd.Series) -> pd.Series:
    """Parse a date column with the single format that fits the most rows.

    Any clock time is ignored. Day-first formats are tried before month-first, so they win a tie.
    Each distinct text is parsed once, which keeps large files fast.
    """
    cleaned = text.str.strip().str.replace(_TIME_PART, "", regex=True).str.strip()
    unique = pd.Series(cleaned.unique())
    best = pd.Series(pd.NaT, index=unique.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        try:
            parsed = pd.to_datetime(unique, format=fmt, errors="coerce")
            if getattr(parsed.dt, "tz", None) is not None:
                parsed = parsed.dt.tz_localize(None)
            parsed = parsed.where(parsed.dt.year.between(1990, 2100))
            parsed = parsed.dt.normalize().astype("datetime64[ns]")
        except (ValueError, TypeError, AttributeError, OverflowError):
            continue
        if parsed.notna().sum() > best.notna().sum():
            best = parsed
        if best.notna().all():
            break
    lookup = pd.Series(best.to_numpy(), index=unique.to_numpy())
    return cleaned.map(lookup).astype("datetime64[ns]")


def _numbers(text: pd.Series) -> pd.Series:
    values = pd.to_numeric(text.str.strip(), errors="coerce").astype(float)
    return values.where(np.isfinite(values) & (values.abs() <= MAX_NUMBER))


def load_sales(file: Any, mapping: dict[str, str]) -> tuple[pd.DataFrame, ValidationReport]:
    """Load sales rows into columns date, sku, quantity, price (price may be NaN)."""
    raw, bad_lines = _read_csv(file)
    missing = [f for f in REQUIRED_SALES_FIELDS if mapping.get(f) not in raw.columns]
    if missing:
        raise IngestError("Missing required column(s): " + ", ".join(missing) + ".")
    used = [mapping[f] for f in SALES_FIELDS if mapping.get(f) in raw.columns]
    if len(used) != len(set(used)):
        raise IngestError("Each field must be mapped to a different column.")

    report = ValidationReport(rows_read=len(raw) + bad_lines)
    report.reject("malformed line", bad_lines)
    frame = pd.DataFrame({
        "date": _parse_dates(raw[mapping["date"]]),
        "sku": raw[mapping["sku"]].str.strip(),
        "quantity": _numbers(raw[mapping["quantity"]]),
    })
    if mapping.get("price") in raw.columns:
        price = _numbers(raw[mapping["price"]])
        frame["price"] = price.where(price >= 0)
    else:
        frame["price"] = np.nan

    checks = (
        ("unparseable date", lambda f: f["date"].isna()),
        ("empty SKU", lambda f: f["sku"] == ""),
        ("SKU longer than 64 characters", lambda f: f["sku"].str.len() > MAX_SKU_LENGTH),
        ("non-numeric quantity", lambda f: f["quantity"].isna()),
        ("negative quantity (return, dropped)", lambda f: f["quantity"] < 0),
    )
    for reason, test in checks:
        mask = test(frame)
        report.reject(reason, int(mask.sum()))
        frame = frame[~mask]
    if frame.empty:
        raise IngestError("No valid sales rows were found. Check the column mapping and date format.")

    report.rows_accepted = len(frame)
    priced = frame["price"].notna()
    frame = frame.assign(
        value=(frame["quantity"] * frame["price"]).where(priced, 0.0),
        priced_qty=frame["quantity"].where(priced, 0.0),
    )
    grouped = frame.groupby(["sku", "date"], as_index=False)[["quantity", "value", "priced_qty"]].sum()
    grouped["price"] = grouped["value"] / grouped["priced_qty"].where(grouped["priced_qty"] > 0)
    report.duplicates_merged = len(frame) - len(grouped)
    report.skus_found = int(grouped["sku"].nunique())
    return grouped[["date", "sku", "quantity", "price"]], report


def load_items(file: Any, defaults: dict[str, int]) -> tuple[pd.DataFrame, ValidationReport]:
    """Load the items file, applying defaults for lead time, MOQ and on-order."""
    raw, bad_lines = _read_csv(file)
    raw.columns = [c.lower() for c in raw.columns]
    missing = [c for c in ("sku", "stock_on_hand", "unit_cost") if c not in raw.columns]
    if missing:
        raise IngestError("Items file is missing column(s): " + ", ".join(missing) + ".")

    report = ValidationReport(rows_read=len(raw) + bad_lines)
    report.reject("malformed line", bad_lines)
    blank = pd.Series("", index=raw.index)
    frame = pd.DataFrame({
        "sku": raw["sku"].str.strip(),
        "stock_on_hand": _numbers(raw["stock_on_hand"]),
        "unit_cost": _numbers(raw["unit_cost"]),
    })

    for column, minimum, whole in (("lead_time_days", 1, True), ("moq", 1, True), ("on_order", 0, False)):
        values = _numbers(raw.get(column, blank))
        valid = values >= minimum
        if whole:
            valid &= values == np.floor(values)
        count = int((~valid).sum())
        if count:
            report.notes.append(f"{column}: default {defaults[column]} used for {count} row(s).")
        frame[column] = values.where(valid, defaults[column])

    checks = (
        ("empty or over-long SKU", lambda f: (f["sku"] == "") | (f["sku"].str.len() > MAX_SKU_LENGTH)),
        ("stock_on_hand missing or negative", lambda f: ~(f["stock_on_hand"] >= 0)),
        ("unit_cost missing or negative", lambda f: ~(f["unit_cost"] >= 0)),
    )
    for reason, test in checks:
        mask = test(frame)
        report.reject(reason, int(mask.sum()))
        frame = frame[~mask]
    if frame.empty:
        raise IngestError("No valid item rows were found.")

    before = len(frame)
    frame = frame.drop_duplicates("sku", keep="last")
    report.duplicates_merged = before - len(frame)
    if report.duplicates_merged:
        report.notes.append("Repeated SKUs: the last row for each SKU was kept.")
    report.rows_accepted = len(frame)
    report.skus_found = len(frame)
    return frame.astype({"lead_time_days": int, "moq": int}).reset_index(drop=True), report


def to_daily(sales_df: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, pd.Series]:
    """Zero-filled daily demand per SKU, from its first sale to the as-of date."""
    as_of = pd.Timestamp(as_of).normalize()
    result: dict[str, pd.Series] = {}
    for sku, group in sales_df[sales_df["date"] <= as_of].groupby("sku"):
        daily = group.groupby("date")["quantity"].sum()
        sold = daily[daily > 0]
        start = sold.index.min() if len(sold) else daily.index.min()
        result[str(sku)] = daily.reindex(pd.date_range(start, as_of, freq="D"), fill_value=0.0).astype(float)
    return result
