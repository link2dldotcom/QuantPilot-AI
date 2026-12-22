from types import SimpleNamespace

import numpy as np
import pandas as pd

from app import services
from app.volume_turnover_ma_strategy import (
    STAGES,
    analyze_volume_turnover_ma,
)


def _frame(closes, *, volumes=None, turnovers=None):
    count = len(closes)
    dates = pd.bdate_range(end="2026-12-17", periods=count)
    closes = np.asarray(closes, dtype=float)
    opens = closes * 0.999
    highs = np.maximum(opens, closes) * 1.004
    lows = np.minimum(opens, closes) * 0.996
    volumes = np.full(count, 1_000_000.0) if volumes is None else np.asarray(volumes, dtype=float)
    turnovers = np.full(count, 2.0) if turnovers is None else np.asarray(turnovers, dtype=float)
    return pd.DataFrame(
        {
            "trade_date": dates.date,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": closes * volumes,
            "turnover_rate": turnovers,
            "pct_change": pd.Series(closes).pct_change().fillna(0) * 100,
        }
    )


def test_volume_breakout_stage_gives_buy_signal():
    closes = (
        list(np.linspace(8.0, 8.5, 30))
        + list(np.linspace(8.5, 10.6, 49))
        + [11.0]
    )
    volumes = [1_000_000.0] * 79 + [3_500_000.0]
    turnovers = [2.0] * 79 + [5.0]

    analysis = analyze_volume_turnover_ma(_frame(closes, volumes=volumes, turnovers=turnovers))

    assert analysis["stage"] == "volume_breakout"
    assert analysis["signal"]["action"] == "buy_watch"
    assert analysis["suggested_quantity"] > 0
    assert "放量突破" in analysis["signal"]["detail"]


def test_overheat_filter_downgrades_buy_to_watch():
    closes = (
        list(np.linspace(10.0, 12.0, 75))
        + [12.6, 13.3, 14.5, 16.0, 17.5]
    )
    volumes = [1_000_000.0] * 75 + [2_500_000.0, 2_500_000.0, 3_000_000.0, 3_500_000.0, 4_000_000.0]
    turnovers = [2.0] * 75 + [6.0, 7.0, 8.0, 9.0, 10.0]

    analysis = analyze_volume_turnover_ma(_frame(closes, volumes=volumes, turnovers=turnovers))

    assert analysis["overheat"]["overheated"] is True
    assert analysis["signal"]["action"] == "wait"
    assert analysis["signal"]["title"] == "过热降温，观察不买入"
    assert analysis["suggested_quantity"] == 0
    assert "过热过滤" in analysis["signal"]["detail"]
    assert any(
        check["name"].startswith("过热过滤") and check["passed"] is False
        for check in analysis["checks"]
    )


def test_trend_break_stage_gives_sell_signal():
    closes = list(np.linspace(20.0, 10.5, 79)) + [9.8]
    volumes = [1_000_000.0] * 79 + [2_500_000.0]

    analysis = analyze_volume_turnover_ma(_frame(closes, volumes=volumes))

    assert analysis["stage"] == "trend_break"
    assert analysis["signal"]["action"] == "sell"
    assert analysis["stage_name"] == STAGES["trend_break"][0]


def test_shrinking_pullback_stays_in_wait():
    closes = list(np.linspace(6.0, 12.0, 75)) + [11.9, 11.75, 11.6, 11.5, 11.35]
    volumes = [1_000_000.0] * 75 + [400_000.0, 380_000.0, 360_000.0, 340_000.0, 320_000.0]
    turnovers = [2.0] * 75 + [0.8, 0.7, 0.65, 0.6, 0.55]

    analysis = analyze_volume_turnover_ma(
        _frame(closes, volumes=volumes, turnovers=turnovers)
    )

    assert analysis["stage"] == "shrink_pullback"
    assert analysis["signal"]["action"] == "wait"
    assert analysis["suggested_quantity"] == 0


def test_volume_turnover_pool_advice_maps_buy(monkeypatch):
    closes = (
        list(np.linspace(8.0, 8.5, 30))
        + list(np.linspace(8.5, 10.6, 49))
        + [11.0]
    )
    volumes = [1_000_000.0] * 79 + [3_500_000.0]
    turnovers = [2.0] * 79 + [5.0]
    frame = _frame(closes, volumes=volumes, turnovers=turnovers)
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: frame)

    advice = services._volume_turnover_pool_advice(
        None, SimpleNamespace(symbol="600001", quantity=0)
    )

    assert advice["action"] == "buy"
    assert advice["title"].startswith("量比换手均线·")
    assert advice["suggested_quantity"] > 0
    assert advice["trade_date"] == "2026-12-17"
