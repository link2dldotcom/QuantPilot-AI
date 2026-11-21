from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.mtf_strategy import evaluate_ashare_mtf
from app import services


def _bars(periods, end, frequency):
    times = pd.date_range(end=end, periods=periods, freq=frequency)
    closes = np.linspace(10, 12, periods)
    return pd.DataFrame(
        {
            "trade_time": times,
            "trade_date": times.date,
            "open": closes - 0.02,
            "high": closes + 0.04,
            "low": closes - 0.05,
            "close": closes,
            "volume": np.full(periods, 1000.0),
        }
    )


def test_mtf_analysis_does_not_buy_when_required_external_filters_are_unknown():
    daily_dates = pd.bdate_range(end="2025-01-03", periods=80)
    daily_close = np.linspace(10, 12, len(daily_dates))
    daily = pd.DataFrame(
        {
            "trade_date": daily_dates.date,
            "open": daily_close - 0.02,
            "high": daily_close + 0.04,
            "low": daily_close - 0.05,
            "close": daily_close,
            "volume": np.full(len(daily_dates), 1000.0),
        }
    )
    index = daily[["trade_date", "close"]].copy()
    now = datetime(2025, 1, 3, 14, 30, tzinfo=timezone(timedelta(hours=8)))

    result = evaluate_ashare_mtf(
        daily,
        _bars(80, "2025-01-03 14:00", "1h"),
        index,
        now=now,
    )

    assert result["strategy"] == "ashare_mtf"
    assert result["action"] == "wait"
    assert result["chart_setup"] is False
    assert result["signal_date"] == "2025-01-03"
    assert result["timeframes"]["hourly_bars"] == 79
    assert "quarter_hour_bars" not in result["timeframes"]
    assert all(not item["name"].startswith("15M") for item in result["checks"])
    assert next(item for item in result["checks"] if item["name"] == "板块热度")[
        "passed"
    ] is None


def test_mtf_analysis_requires_sufficient_history():
    daily = (
        _bars(30, "2025-01-03 14:00", "1D")
        .drop(columns=["trade_date"])
        .rename(columns={"trade_time": "trade_date"})
    )
    hourly = _bars(80, "2025-01-03 14:00", "1h")
    index = pd.DataFrame(columns=["trade_date", "close"])

    with pytest.raises(ValueError, match="Insufficient MTF history"):
        evaluate_ashare_mtf(daily, hourly, index)


def test_mtf_service_fetches_only_hourly_bars(monkeypatch):
    calls = []
    stock = SimpleNamespace(name="示例股份", quantity=200, cost_price=10.0)
    monkeypatch.setattr(
        services,
        "load_bars",
        lambda db, symbol: pd.DataFrame(
            [{"trade_date": pd.Timestamp("2025-01-03").date()}]
        ),
    )
    monkeypatch.setattr(
        services,
        "fetch_intraday_bars",
        lambda symbol, period, **kwargs: (
            calls.append((symbol, period, kwargs))
            or pd.DataFrame().assign(period=period)
        ),
    )
    monkeypatch.setattr(services, "load_market_index_bars", lambda db, code: pd.DataFrame())
    monkeypatch.setattr(
        services,
        "evaluate_ashare_mtf",
        lambda daily, hourly, index, **kwargs: {
            "strategy": "ashare_mtf",
            "signal_date": "2025-01-03",
            "action": "wait",
        },
    )

    result = services.analyze_ashare_mtf_symbol(
        SimpleNamespace(get=lambda model, symbol: stock),
        "600001",
        initial_capital=50_000,
    )

    assert [call[1] for call in calls] == ["60"]
    assert all(call[0] == "600001" for call in calls)
    assert result["stock_name"] == "示例股份"
    assert result["daily_data_date"] == "2025-01-03"
