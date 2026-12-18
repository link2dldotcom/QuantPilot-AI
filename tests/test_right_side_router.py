from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException

from app import right_side_router


def _stored_bars(dates):
    return pd.DataFrame({
        "trade_date": dates,
        "open": [10.0] * len(dates),
        "high": [10.2] * len(dates),
        "low": [9.9] * len(dates),
        "close": [10.1] * len(dates),
        "volume": [1000.0] * len(dates),
        "turnover_rate": [2.0] * len(dates),
        "amount": [10000.0] * len(dates),
        "pct_change": [1.0] * len(dates),
    })


def test_portfolio_screen_requires_enabled_local_stock_pool(monkeypatch):
    monkeypatch.setattr(right_side_router, "get_stocks", lambda db: [])

    with pytest.raises(HTTPException) as error:
        right_side_router.portfolio_screen(db=object())

    assert error.value.status_code == 404


def test_portfolio_screen_scans_latest_local_day_only(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=63)
    stocks = [
        SimpleNamespace(symbol="000001", name="本地甲"),
        SimpleNamespace(symbol="600001", name="本地乙"),
        SimpleNamespace(symbol="300001", name="无行情"),
    ]
    bars_by_symbol = {
        "000001": _stored_bars(dates),
        "600001": _stored_bars(dates[:-1]),
        "300001": pd.DataFrame(),
    }
    scanned = {}
    monkeypatch.setattr(right_side_router, "get_stocks", lambda db: stocks)
    monkeypatch.setattr(
        right_side_router,
        "load_bars",
        lambda db, symbol: bars_by_symbol[symbol],
    )
    monkeypatch.setattr(right_side_router, "prepare_daily_data", lambda bars, **kwargs: bars)

    def screen(bars):
        scanned["codes"] = sorted(bars["code"].unique())
        scanned["row_count"] = len(bars)
        return {
            "as_of_date": dates[-1].date().isoformat(),
            "buyable_count": 1,
            "watch_count": 0,
            "candidates": [{
                "code": "000001",
                "status": "buyable",
                "start_date": dates[-4].date().isoformat(),
                "start_return_pct": 0.06,
                "start_volume_ratio": 2.0,
                "signal_date": dates[-1].date().isoformat(),
                "close": 10.1,
                "turnover_rate": 4.0,
                "volume_ratio": 1.5,
                "pullback_pct": 6.0,
                "strength": 1.2,
            }],
        }

    monkeypatch.setattr(right_side_router, "screen_volume_pullback_candidates", screen)

    result = right_side_router.portfolio_screen(db=object())

    assert scanned == {"codes": ["000001"], "row_count": 63}
    assert result["data_source"] == "本地股票池与本地日线"
    assert result["as_of_date"] == dates[-1].date().isoformat()
    assert result["stock_pool_count"] == 3
    assert result["scanned_count"] == 1
    assert result["candidate_count"] == 1
    assert result["buyable_count"] == 1
    assert result["watch_count"] == 0
    assert result["candidates"][0]["stock_name"] == "本地甲"
    assert result["candidates"][0]["start_return_pct"] == 6.0
    assert "skipped_filters" not in result
    assert [stock["code"] for stock in result["excluded_stocks"]] == [
        "600001",
        "300001",
    ]
