import pandas as pd
import pytest

import app.backtest as backtest_module
from app.backtest import (
    _score_today_advice,
    backtest_bars,
    recommend_backtest_conditions,
)


def _market_index_bars(bars):
    dates = list(bars["trade_date"])
    previous_date = (pd.Timestamp(dates[0]) - pd.Timedelta(days=1)).date()
    return pd.DataFrame(
        {
            "trade_date": [previous_date, *dates],
            "close": [100.0] * (len(dates) + 1),
        }
    )


def test_backtest_executes_next_open_and_reports_trade_metrics(monkeypatch):
    rows = 65
    opens = [100.0] * rows
    opens[61] = 110
    opens[64] = 90
    scores = [0.0] * rows
    scores[59] = 70
    scores[60] = 40
    scores[62] = 70
    scores[63] = 40
    frame = pd.DataFrame(
        {
            "trade_date": pd.date_range("2025-01-01", periods=rows).date,
            "open": opens,
            "high": [120.0] * rows,
            "low": [80.0] * rows,
            "close": [100.0] * rows,
            "volume": [1000.0] * rows,
            "mock_score": scores,
        }
    )

    def fake_score_latest(history):
        return {"total_score": history.iloc[-1]["mock_score"]}

    monkeypatch.setattr(backtest_module, "score_latest", fake_score_latest)
    index_bars = _market_index_bars(frame)
    result = backtest_bars(
        frame,
        initial_capital=10_000,
        cost_rate=0.001,
        market_index_bars=index_bars,
    )

    assert result["trade_count"] == 2
    assert result["trades"][0]["entry_date"] == str(frame.iloc[60]["trade_date"])
    assert result["trades"][0]["exit_date"] == str(frame.iloc[61]["trade_date"])
    assert result["trades"][0]["exit_price"] == 110
    entry_point = next(point for point in result["chart_data"] if point["buy"])
    exit_point = next(point for point in result["chart_data"] if point["sell"])
    assert entry_point["buy_price"] == result["trades"][0]["entry_price"]
    assert exit_point["sell_price"] == result["trades"][0]["exit_price"]
    assert result["trades"][1]["exit_price"] == 90
    assert result["win_rate_pct"] == 50
    assert result["profit_loss_ratio"] > 0
    assert result["max_drawdown_pct"] < 0
    assert result["cost_per_side_pct"] == 0.1
    expected_ending_equity = (
        10_000 / (100 * 1.001) * 110 * 0.999
        / (100 * 1.001) * 90 * 0.999
    )
    assert result["ending_equity"] == pytest.approx(expected_ending_equity, abs=0.01)
    assert result["total_return_pct"] == pytest.approx(
        (expected_ending_equity / 10_000 - 1) * 100, abs=0.0001
    )
    assert result["annualized_return_pct"] == pytest.approx(
        ((expected_ending_equity / 10_000) ** (252 / (rows - 1)) - 1) * 100,
        abs=0.0001,
    )

    custom_result = backtest_bars(
        frame,
        initial_capital=10_000,
        cost_rate=0.001,
        entry_score_threshold=65,
        exit_score_threshold=40,
        market_index_bars=index_bars,
    )
    assert "score >= 65" in custom_result["entry_rule"]
    assert custom_result["exit_rule"] == "score < 40"
    assert custom_result["trades"][1]["exit_reason"] == "end_of_period"

    higher_entry_result = backtest_bars(
        frame,
        initial_capital=10_000,
        entry_score_threshold=75,
        exit_score_threshold=50,
        market_index_bars=index_bars,
    )
    assert "score >= 75" in higher_entry_result["entry_rule"]
    assert higher_entry_result["trade_count"] == 0

    with pytest.raises(ValueError, match="exit_score_threshold must be less"):
        backtest_bars(
            frame,
            entry_score_threshold=50,
            exit_score_threshold=50,
        )


def test_score_strategy_blocks_buys_when_market_filter_fails(monkeypatch):
    rows = 65
    frame = pd.DataFrame(
        {
            "trade_date": pd.date_range("2025-01-01", periods=rows).date,
            "open": [100.0] * rows,
            "high": [101.0] * rows,
            "low": [99.0] * rows,
            "close": [100.0] * rows,
            "volume": [1000.0] * rows,
            "mock_score": [70.0 if index == 59 else 0.0 for index in range(rows)],
        }
    )
    index_bars = _market_index_bars(frame)
    index_bars.loc[60, "close"] = 98
    monkeypatch.setattr(backtest_module, "score_latest", lambda history: {
        "total_score": history.iloc[-1]["mock_score"]
    })

    result = backtest_bars(
        frame,
        market_index_bars=index_bars,
        minimum_history_days=60,
    )

    assert result["trade_count"] == 0


def test_recommends_thresholds_with_highest_historical_return(monkeypatch):
    frame = pd.DataFrame(
        {
            "trade_date": pd.date_range("2025-01-01", periods=4).date,
            "open": [100.0, 100.0, 150.0, 200.0],
            "high": [101.0, 101.0, 151.0, 201.0],
            "low": [99.0, 99.0, 149.0, 199.0],
            "close": [100.0, 100.0, 150.0, 200.0],
            "volume": [1000.0] * 4,
            "mock_score": [80.0, 10.0, 90.0, 10.0],
        }
    )
    monkeypatch.setattr(backtest_module, "add_indicators", lambda bars: bars)
    monkeypatch.setattr(
        backtest_module,
        "score_latest",
        lambda history: {"total_score": history.iloc[-1]["mock_score"]},
    )

    recommendation = recommend_backtest_conditions(
        frame,
        initial_capital=10_000,
        cost_rate=0,
        minimum_history_days=1,
        market_index_bars=_market_index_bars(frame),
    )

    assert recommendation["entry_score_threshold"] == 80
    assert recommendation["exit_score_threshold"] == 0
    assert recommendation["tested_combinations"] == 5050
    assert recommendation["estimated_total_return_pct"] == 100
    result = backtest_bars(
        frame,
        initial_capital=10_000,
        cost_rate=0,
        minimum_history_days=1,
        entry_score_threshold=recommendation["entry_score_threshold"],
        exit_score_threshold=recommendation["exit_score_threshold"],
        market_index_bars=_market_index_bars(frame),
    )
    assert result["total_return_pct"] == recommendation["estimated_total_return_pct"]


def test_score_strategy_today_advice_considers_managed_position():
    factor_names = (
        "trend",
        "volume_price",
        "turnover",
        "momentum",
        "risk",
        "chip_concentration",
        "main_fund_flow",
    )
    factor_scores = {name: 10.0 for name in factor_names}
    factor_details = {name: f"{name} details" for name in factor_names}
    market_check = {
        "name": "大盘过滤：上证综指",
        "passed": True,
        "description": "指数条件满足",
    }
    entry = _score_today_advice(
        70, 65, 50, 0, "2025-01-01", factor_scores, factor_details, market_check
    )
    assert entry["action"] == "buy"
    assert "最新总分70.0/100" in entry["detail"]
    assert len(entry["checks"]) == 8
    assert entry["checks"][0]["description"] == "贡献10.0分；trend details"
    assert entry["signal_date"] == "2025-01-01"

    exit_signal = _score_today_advice(
        40, 65, 50, 300, "2025-01-01", factor_scores, factor_details, market_check
    )
    assert exit_signal["action"] == "sell"
    assert exit_signal["suggested_quantity"] == 300

    blocked_entry = _score_today_advice(
        70,
        65,
        50,
        0,
        "2025-01-01",
        factor_scores,
        factor_details,
        {**market_check, "passed": False},
    )
    assert blocked_entry["action"] == "wait"
    assert blocked_entry["title"] == "大盘过滤未通过，暂停买入"
