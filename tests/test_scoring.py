import pandas as pd
import pytest
from app.indicators import add_indicators
from app.scoring import identify_patterns, score_latest


def test_indicator_and_score_returns_valid_range():
    dates = pd.date_range("2025-01-01", periods=100, freq="B")
    close = [10 + i * 0.03 for i in range(100)]
    frame = pd.DataFrame({
        "trade_date": dates.date,
        "open": close,
        "high": [x * 1.01 for x in close],
        "low": [x * 0.99 for x in close],
        "close": close,
        "volume": [100000 + i * 100 for i in range(100)],
        "turnover_rate": [1.5] * 100,
    })
    enriched = add_indicators(frame)
    result = score_latest(enriched)
    assert 0 <= result["total_score"] <= 100
    assert set(result["factor_scores"]) == {
        "trend", "volume_price", "turnover", "momentum", "risk"
    }
    assert result["available_factors_weight_pct"] == 80
    assert result["coverage_group"] == "high"
    assert sum(result["factor_scores"].values()) == result["total_score"]
    assert "turnover" in result["factor_scores"]
    assert sum(result["factor_scores"].values()) == result["total_score"]
    assert result["metrics"]["chip_concentration_70_change_5d_pct_points"] is None
    assert result["metrics"]["main_net_inflow_ratio_5d_pct"] is None
    assert "patterns" in result


def test_score_includes_chip_and_fund_flow_factors():
    dates = pd.date_range("2025-01-01", periods=100, freq="B")
    close = [10 + i * 0.03 for i in range(100)]
    frame = pd.DataFrame({
        "trade_date": dates.date,
        "open": close,
        "high": [x * 1.01 for x in close],
        "low": [x * 0.99 for x in close],
        "close": close,
        "volume": [100000 + i * 100 for i in range(100)],
        "amount": [1000.0] * 100,
        "turnover_rate": [1.5] * 100,
        "chip_concentration_70": [0.15] * 95 + [0.14] * 5,
        "main_net_inflow": [10.0] * 100,
    })

    result = score_latest(add_indicators(frame))

    assert result["available_factors_weight_pct"] == 100
    assert result["coverage_group"] == "full"
    assert set(result["factor_scores"]) == {
        "trend", "volume_price", "turnover", "momentum", "risk",
        "chip_concentration", "main_fund_flow",
    }
    assert result["metrics"]["chip_concentration_70_change_5d_pct_points"] == -1
    assert result["metrics"]["main_net_inflow_5d"] == 50
    assert result["metrics"]["main_net_inflow_ratio_5d_pct"] == 1
    assert sum(result["factor_scores"].values()) == result["total_score"]


def test_missing_turnover_is_not_counted_as_neutral_factor():
    dates = pd.date_range("2025-01-01", periods=100, freq="B")
    close = [10 + i * 0.03 for i in range(100)]
    frame = pd.DataFrame({
        "trade_date": dates.date,
        "open": close,
        "high": [x * 1.01 for x in close],
        "low": [x * 0.99 for x in close],
        "close": close,
        "volume": [100000 + i * 100 for i in range(100)],
    })

    result = score_latest(add_indicators(frame))

    assert "turnover" not in result["factor_scores"]
    assert "chip_concentration" not in result["factor_scores"]
    assert "main_fund_flow" not in result["factor_scores"]
    assert result["available_factors_weight_pct"] == 70
    assert result["coverage_group"] == "medium"
    assert sum(result["factor_scores"].values()) == result["total_score"]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {"price_range_20d_pct": 12, "volume_ratio_5_20": 1.3, "return_5d": 1},
            ["疑似吸筹"],
        ),
        (
            {"close": 97, "volume_ratio_5_20": 1.6, "return_5d": -3},
            ["放量出货"],
        ),
        (
            {
                "close": 105,
                "ma20": 103,
                "volume_ratio_5_20": 0.7,
                "return_5d": -2,
                "return_20d": 6,
            },
            ["缩量回调"],
        ),
        (
            {"close": 106, "high_20d_prev": 105, "volume_ratio_5_20": 1.3},
            ["突破确认"],
        ),
        ({}, []),
    ],
)
def test_identify_daily_bar_patterns(overrides, expected):
    row = pd.Series(
        {
            "close": 100,
            "ma20": 100,
            "volume_ratio_5_20": 1,
            "return_5d": 0,
            "return_20d": 0,
            "high_20d_prev": 105,
            "price_range_20d_pct": 10,
            **overrides,
        }
    )

    assert identify_patterns(row) == expected
