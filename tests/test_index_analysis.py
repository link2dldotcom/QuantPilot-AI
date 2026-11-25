import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from app import data_provider
import app.long_term_router as long_term_router
from app.long_term_router import analyze_index


def _raise_runtime_error(*args, **kwargs):
    raise RuntimeError("provider unavailable")


def _make_ohlcv(count: int = 420, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=count)
    trend = np.linspace(3000.0, 3600.0, count)
    wave = np.sin(np.linspace(0, 8 * np.pi, count)) * 60
    close = trend + wave + rng.normal(0, 4, count)
    open_price = close + rng.normal(0, 8, count)
    high = np.maximum(open_price, close) + np.abs(rng.normal(0, 12, count))
    low = np.minimum(open_price, close) - np.abs(rng.normal(0, 12, count))
    volume = rng.integers(1_000_000, 5_000_000, count).astype(float)
    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_fetch_index_daily_bars_falls_back_to_sina(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "index_zh_hist_em",
        _raise_runtime_error,
    )
    frame = _make_ohlcv(count=300)
    frame = frame.rename(columns={"trade_date": "date"})
    monkeypatch.setattr(
        data_provider.ak,
        "index_zh_daily_sina",
        lambda symbol: frame,
    )

    result = data_provider.fetch_index_daily_bars("000300", start_date="20220101")

    assert result.attrs["data_source"] == "sina"
    assert "东方财富" in result.attrs["data_source_warning"]
    assert {"trade_date", "open", "high", "low", "close", "volume"}.issubset(
        result.columns
    )
    assert result["trade_date"].is_monotonic_increasing


def test_analyze_index_returns_index_metadata(monkeypatch):
    bars = _make_ohlcv()
    bars.attrs["data_source"] = "baostock"
    bars.attrs["data_source_warning"] = "东方财富指数日线数据源不可用，已切换BaoStock备用源"
    monkeypatch.setattr(
        long_term_router,
        "fetch_index_daily_bars",
        lambda code, start_date=None: bars,
    )

    result = analyze_index(
        code="000300",
        initial_capital=100_000,
        risk_pct=0.01,
        atr_multiple=2.0,
        max_position_pct=0.3,
    )

    assert result["instrument_type"] == "index"
    assert result["instrument_name"] == "沪深300"
    assert result["data_source"] == "baostock"
    assert "备用源" in result["data_source_warning"]
    assert 0 <= result["total_score"] <= 100
    assert result["position"]["position_pct"] >= 0


def test_analyze_index_rejects_unsupported_code():
    with pytest.raises(HTTPException) as excinfo:
        analyze_index(
            code="000999",
            initial_capital=100_000,
            risk_pct=0.01,
            atr_multiple=2.0,
            max_position_pct=0.3,
        )

    assert excinfo.value.status_code == 400
    assert "暂不支持" in excinfo.value.detail
