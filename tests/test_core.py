"""Known-answer tests. Expected values are worked out by hand."""
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from reorderiq import classify, explain, forecast, inventory
from reorderiq.export import safe_csv


@pytest.mark.parametrize("series, adi, cv2, pattern", [
    ([10, 10, 10, 10], 1.0, 0.0, "Smooth"),
    ([1, 9, 1, 9], 1.0, 0.64, "Erratic"),            # mean 5, std 4
    ([5, 0, 0, 5, 0, 0, 5], 3.0, 0.0, "Intermittent"),
    ([1, 0, 0, 9, 0, 0], 3.0, 0.64, "Lumpy"),
])
def test_four_demand_patterns(series, adi, cv2, pattern):
    got_adi, got_cv2 = classify.adi_cv2(np.array(series))
    assert got_adi == pytest.approx(adi)
    assert got_cv2 == pytest.approx(cv2)
    assert classify.demand_pattern(got_adi, got_cv2) == pattern


def test_single_sale_is_infinite_adi():
    assert classify.adi_cv2(np.array([0, 7, 0])) == (math.inf, 0.0)


def test_abc_cut_offs():
    got = classify.abc_classes({"p": 50, "q": 30, "r": 15, "s": 5})
    assert got == {"p": "A", "q": "A", "r": "B", "s": "C"}  # cumulative 50, 80, 95, 100


def test_worked_reorder_example():
    # z = 1.644854; SS = 1.644854 * 3 * sqrt(12) = 17.0938
    plan = inventory.make_plan(daily_rate=10, sigma_d=3, lead_time=5, review_days=7, service_level=0.95,
                               stock=60, on_order=0, moq=1, as_of=date(2026, 1, 1))
    assert plan.safety_stock == pytest.approx(17.094, abs=0.001)
    assert plan.reorder_point == pytest.approx(67.094, abs=0.001)
    assert plan.order_up_to == pytest.approx(137.094, abs=0.001)
    assert plan.order_qty == 78          # 137.094 - 60 = 77.094, rounded up
    assert plan.days_of_cover == 6
    assert plan.urgency == "High"
    assert plan.stockout_date == date(2026, 1, 7)
    assert plan.order_by_date == date(2026, 1, 1)


def test_moq_rounding():
    assert inventory.round_to_moq(23, 10) == 30
    assert inventory.round_to_moq(0, 10) == 0
    assert inventory.round_to_moq(20, 10) == 20


@pytest.mark.parametrize("cover, position, expected", [
    (4.9, 500, "Critical"), (5.1, 50, "High"), (5.1, 67, "High"),
    (8, 80, "Watch"), (14, 137, "Watch"), (14, 137.1, "OK"),
])
def test_urgency_boundaries(cover, position, expected):
    assert inventory.urgency_level(cover, 5, position, 67, 10) == expected


def test_croston_sba():
    # Demand of 6 every third day: size 6, interval 3 -> 0.95 * 6 / 3 = 1.9
    assert forecast.croston_sba(np.array([0, 0, 6] * 10, dtype=float)) == pytest.approx(1.9)


def test_flat_series_with_old_level_shift_prefers_a_simple_model():
    series = np.array([30.0] * 60 + [10.0] * 90)
    result = forecast.forecast_sku(series, "Smooth")
    assert result.model_name in (forecast.MA, forecast.SES)
    assert result.daily_rate == pytest.approx(10, abs=0.01)
    assert result.improvement_pct > 0


def test_weekly_pattern_picks_seasonal_naive():
    # Weekly shape that doubled one week before the 28-day holdout: only the last
    # 7 training days predict the holdout exactly.
    series = np.array([20, 5, 5, 5, 5, 0, 0] * 20, dtype=float)
    series[105:] *= 2
    result = forecast.forecast_sku(series, "Erratic")
    assert result.model_name == forecast.SNAIVE
    assert result.score == 0
    assert result.weekly_pattern == [40, 10, 10, 10, 10, 0, 0]


def test_flat_series_never_reports_negative_gain():
    result = forecast.forecast_sku(np.full(100, 10.0), "Smooth")
    assert result.model_name == forecast.BASELINE
    assert result.improvement_pct is None
    assert "no candidate model beat" in explain.model_evidence("Smooth", result)


def test_zero_demand_is_dead_stock_without_errors():
    demand = np.zeros(120)
    result = forecast.forecast_sku(demand, "Intermittent")
    plan = inventory.make_plan(daily_rate=result.daily_rate, sigma_d=0, lead_time=7, review_days=7,
                               service_level=0.95, stock=50, on_order=0, moq=1, as_of=date(2026, 1, 1))
    dead = classify.is_dead_stock(demand, 50, plan.days_of_cover)
    text = explain.explain(pattern="Intermittent", forecast=result, plan=plan, lead_time=7,
                           as_of=date(2026, 1, 1), dead_stock=dead, sold_60d=0)
    assert dead and plan.order_qty == 0 and plan.stockout_date is None
    assert "dead stock" in text


def test_safe_csv_blocks_formulas_but_keeps_numbers():
    frame = pd.DataFrame({"text": ["=cmd", "+1", "-1", "@x", "\tx", "\rx", "ok"],
                          "number": [-1, 2, 3, 4, 5, 6, 7]})
    out = safe_csv(frame).decode()
    for expected in ("'=cmd,-1", "'+1,2", "'-1,3", "'@x,4", "'\tx,5", '"\'\rx",6', "ok,7"):
        assert expected in out


def test_small_margin_is_flagged_in_the_evidence():
    result = forecast.ForecastResult(model_name=forecast.MA, daily_rate=1, weekly_pattern=None, score=9.93,
                                     baseline_score=10, improvement_pct=0.7, eligible_models=[forecast.MA],
                                     scores={})
    assert "0.7% (a small margin)" in explain.model_evidence("Smooth", result)
    result.improvement_pct = 12.0
    assert "small margin" not in explain.model_evidence("Smooth", result)


def test_high_urgency_with_zero_demand_orders_nothing():
    plan = inventory.make_plan(daily_rate=0, sigma_d=0, lead_time=5, review_days=7, service_level=0.95,
                               stock=0, on_order=0, moq=1, as_of=date(2026, 1, 1))
    assert plan.urgency == "High" and plan.order_qty == 0
    assert "No units to order" in explain._action(plan, date(2026, 1, 1))
