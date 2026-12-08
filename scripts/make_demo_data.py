"""Create the synthetic demo files. Run from the repo root: python scripts/make_demo_data.py"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"
DAYS = 365
END = pd.Timestamp("2026-06-30")
NAMES = ("Notebook", "Gel pen", "Stapler", "Marker set", "A4 ream", "File folder", "Glue stick",
         "Calculator", "Whiteboard eraser", "Lab coat", "Safety goggles", "USB drive")
PROFILES = ("smooth", "smooth", "weekly", "erratic", "intermittent", "lumpy")


def demand(profile: str, level: float, rng: np.random.Generator) -> np.ndarray:
    """Daily unit sales for one synthetic demand profile."""
    if profile == "weekly":
        shape = np.resize([1.5, 1.2, 1.1, 1.0, 1.3, 0.4, 0.1], DAYS)
        return rng.poisson(level * shape)
    if profile == "erratic":
        return np.round(rng.gamma(0.9, level, DAYS))
    if profile == "intermittent":
        return (rng.random(DAYS) < 0.25) * rng.integers(4, 7, DAYS)
    if profile == "lumpy":
        return (rng.random(DAYS) < 0.18) * np.round(rng.gamma(0.8, level * 3, DAYS))
    return rng.poisson(level, DAYS)


def main() -> None:
    """Write data/demo_sales.csv and data/demo_items.csv (seeded, reproducible)."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(end=END, periods=DAYS)
    sales, items = [], []
    for index in range(36):
        sku = f"DEMO-{index + 1:03d} {NAMES[index % len(NAMES)]}"
        level = float(rng.integers(3, 20))
        price = float(rng.integers(20, 400))
        units = demand(PROFILES[index % len(PROFILES)], level, rng).astype(int)
        if index in (33, 34):
            units[-90:] = 0  # stopped selling: dead stock
        if index == 35:
            units[:-20] = 0  # new item: insufficient history
        rate = max(units[-90:].mean(), 0.5)
        cover = (2, 9, 16, 24, 45, 260)[(index + index // 6) % 6]
        lead = int(rng.integers(4, 12))
        stock = 120 if index in (33, 34) else int(rate * cover)
        sales += [(d.date().isoformat(), sku, int(q), price) for d, q in zip(dates, units) if q > 0]
        items.append((sku, stock, lead, round(price * 0.6, 2), int(rng.choice([1, 5, 10, 25])), 0))
    pd.DataFrame(sales, columns=["date", "sku", "quantity", "price"]).to_csv(OUT / "demo_sales.csv", index=False)
    pd.DataFrame(items, columns=["sku", "stock_on_hand", "lead_time_days", "unit_cost", "moq", "on_order"]
                 ).to_csv(OUT / "demo_items.csv", index=False)


if __name__ == "__main__":
    main()
