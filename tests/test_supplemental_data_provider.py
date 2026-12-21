import pandas as pd
import pytest

from app import data_provider


@pytest.fixture(autouse=True)
def reset_eastmoney_circuit_breaker():
    """隔离全局熔断状态，避免其他用例触发的限流冷却影响本文件的断言。"""
    with data_provider._eastmoney_state_lock:
        data_provider._eastmoney_cooldown_until = 0.0
        data_provider._eastmoney_failure_streak = 0
        data_provider._eastmoney_last_request_at = None
    yield
    with data_provider._eastmoney_state_lock:
        data_provider._eastmoney_cooldown_until = 0.0
        data_provider._eastmoney_failure_streak = 0
        data_provider._eastmoney_last_request_at = None


def _estimate_bars(days: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=days)
    close = pd.Series([10 + (index % 10) * 0.08 for index in range(days)])
    high = close * 1.02
    low = close * 0.97
    volume = pd.Series([50000.0 + index * 120 for index in range(days)])
    typical = (high + low + close) / 3
    return pd.DataFrame({
        "trade_date": dates,
        "open": close,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "amount": typical * volume * 100,
    })


def test_fetch_supplemental_factors_computes_chip_from_local_bars(monkeypatch):
    observed = {}
    dates = pd.date_range("2025-01-02", periods=5).strftime("%Y-%m-%d").tolist()

    def fake_flow(**kwargs):
        observed["flow"] = kwargs
        return pd.DataFrame(
            {"日期": dates, "主力净流入-净额": ["1000"] * 5}
        )

    def forbidden_chip(**kwargs):  # noqa: ARG001 - 显式禁止再请求东财筹码接口
        raise AssertionError("筹码集中度不应再请求东方财富")

    monkeypatch.setattr(data_provider.ak, "stock_cyq_em", forbidden_chip)
    monkeypatch.setattr(
        data_provider.ak, "stock_fund_flow_individual_hist_em", fake_flow
    )

    bars = _estimate_bars()
    result, errors = data_provider.fetch_supplemental_factors(
        "300043", bars=bars
    )

    assert errors == []
    assert observed["flow"] == {"symbol": "300043", "market": "sz"}
    assert {"trade_date", "chip_concentration_70", "main_net_inflow"}.issubset(result.columns)
    assert result["chip_concentration_70"].notna().any()
    assert result["chip_concentration_70"].dropna().between(0, 1).all()
    assert result["main_net_inflow"].notna().any()


def test_fetch_supplemental_factors_falls_back_to_local_estimates(monkeypatch):
    def blocked(*args, **kwargs):
        raise data_provider.EastmoneyCircuitOpenError("东方财富疑似触发限流")

    monkeypatch.setattr(data_provider, "_call_eastmoney", blocked)

    result, warnings = data_provider.fetch_supplemental_factors(
        "300043", bars=_estimate_bars()
    )

    assert {"trade_date", "chip_concentration_70", "main_net_inflow"}.issubset(result.columns)
    assert result["chip_concentration_70"].notna().sum() >= 5
    assert result["main_net_inflow"].notna().sum() >= 5
    assert result["chip_concentration_70"].dropna().between(0, 1).all()
    assert not any("筹码集中度" in item and "东方财富" in item for item in warnings)
    assert any("主力资金：东方财富不可用，已使用本地估算" in item for item in warnings)


def test_fetch_supplemental_factors_reports_missing_bars_for_chip(monkeypatch):
    def blocked(*args, **kwargs):
        raise data_provider.EastmoneyCircuitOpenError("东方财富疑似触发限流")

    monkeypatch.setattr(data_provider, "_call_eastmoney", blocked)

    result, warnings = data_provider.fetch_supplemental_factors("300043")

    assert result.empty
    assert any("筹码集中度：日线不足 20 根" in item for item in warnings)


def test_local_estimates_require_ohlcv_columns():
    bars = _estimate_bars().drop(columns=["amount"])

    chip = data_provider.estimate_chip_concentration_70(bars)
    flow = data_provider.estimate_main_net_inflow(bars)

    assert not chip.empty
    assert flow.empty
