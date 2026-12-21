from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from app import data_provider


class FakeBaoStockResult:
    def __init__(self, fields, rows):
        self.error_code = "0"
        self.error_msg = "success"
        self.fields = fields
        self.rows = rows
        self.index = -1

    def next(self):
        self.index += 1
        return self.index < len(self.rows)

    def get_row_data(self):
        return self.rows[self.index]


@pytest.fixture(autouse=True)
def reset_eastmoney_circuit_breaker():
    with data_provider._eastmoney_state_lock:
        data_provider._eastmoney_cooldown_until = 0.0
        data_provider._eastmoney_failure_streak = 0
        data_provider._eastmoney_last_request_at = None
    yield
    with data_provider._eastmoney_state_lock:
        data_provider._eastmoney_cooldown_until = 0.0
        data_provider._eastmoney_failure_streak = 0
        data_provider._eastmoney_last_request_at = None


def test_latest_completed_daily_end_date_uses_china_market_close_time():
    china_timezone = timezone(timedelta(hours=8))

    before_close = datetime(2026, 11, 19, 10, 52, tzinfo=china_timezone)
    after_close = datetime(2026, 11, 19, 15, 5, tzinfo=china_timezone)
    utc_after_close = datetime(2026, 11, 19, 7, 5, tzinfo=timezone.utc)

    assert data_provider.latest_completed_daily_end_date(before_close) == "20261118"
    assert data_provider.latest_completed_daily_end_date(after_close) == "20261119"
    assert data_provider.latest_completed_daily_end_date(utc_after_close) == "20261119"


def test_fetch_us_index_bars_normalizes_and_calculates_daily_change(monkeypatch):
    observed = {}

    def fake_index_us_daily_sina(symbol):
        observed["symbol"] = symbol
        return pd.DataFrame(
            {
                "date": ["2026-11-19", "2026-11-18"],
                "close": ["110", "100"],
            }
        )

    monkeypatch.setattr(
        data_provider.ak, "index_us_daily_sina", fake_index_us_daily_sina
    )

    result = data_provider.fetch_us_index_bars(".INX")

    assert observed["symbol"] == ".INX"
    assert result.iloc[-1]["trade_date"] == pd.Timestamp("2026-11-19").date()
    assert result.iloc[-1]["pct_change"] == pytest.approx(10)
    assert result.attrs["data_source"] == "sina"


def test_fetch_us_index_bars_rejects_unsupported_symbol():
    with pytest.raises(ValueError, match="Unsupported"):
        data_provider.fetch_us_index_bars(".RUT")


def test_fetch_daily_bars_uses_current_akshare_history_api(monkeypatch):
    received = {}

    def fake_stock_zh_a_hist_em(**kwargs):
        received.update(kwargs)
        return pd.DataFrame(
            {
                "日期": ["2025-01-02"],
                "开盘": ["10"],
                "收盘": ["11"],
                "最高": ["12"],
                "最低": ["9"],
                "成交量": ["1000"],
                "成交额": ["11000"],
                "换手率": ["1.5"],
                "涨跌幅": ["10"],
            }
        )

    monkeypatch.setattr(data_provider.ak, "stock_zh_a_hist_em", fake_stock_zh_a_hist_em)

    result = data_provider.fetch_daily_bars("300043", "20250101", "20250131")

    assert received == {
        "symbol": "300043",
        "period": "daily",
        "start_date": "20250101",
        "end_date": "20250131",
        "adjust": data_provider.settings.akshare_adjust,
    }
    assert result.iloc[0]["trade_date"] == pd.Timestamp("2025-01-02").date()
    assert result.iloc[0]["volume"] == 1000
    assert result.attrs["data_source"] == "eastmoney"


def test_fetch_daily_bars_falls_back_to_tencent_when_eastmoney_fails(monkeypatch):
    received = {}

    def fail_eastmoney(**kwargs):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_em",
        fail_eastmoney,
    )

    def fake_tencent_history(**kwargs):
        received.update(kwargs)
        return pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-01-03"],
                "open": [10.0, 10.5],
                "close": [10.5, 11.0],
                "high": [11.0, 11.5],
                "low": [9.5, 10.0],
                "volume": [1000, 1200],
                "amount": [10500, 13200],
                "turnover": [0.01, 0.02],
            }
        )

    monkeypatch.setattr(data_provider.ak, "stock_zh_a_hist_tx", fake_tencent_history)

    result = data_provider.fetch_daily_bars("300043", "20250101", "20250131")

    assert received == {
        "symbol": "300043",
        "start_date": "20250101",
        "end_date": "20250131",
        "adjust": data_provider.settings.akshare_adjust,
    }
    assert result["trade_date"].tolist() == [
        pd.Timestamp("2025-01-02").date(),
        pd.Timestamp("2025-01-03").date(),
    ]
    assert result["volume"].tolist() == [10, 12]
    assert result["turnover_rate"].tolist() == [1.0, 2.0]
    assert pd.isna(result.loc[0, "pct_change"])
    assert result.loc[1, "pct_change"] == pytest.approx(4.7619, abs=0.001)
    assert result.attrs["data_source"] == "tencent"
    assert "腾讯" in result.attrs["data_source_warning"]


def test_fetch_daily_bars_reports_when_all_providers_fail(monkeypatch):
    def fail_eastmoney(**kwargs):
        raise RuntimeError("rate limited")

    def fail_tencent(**kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_em",
        fail_eastmoney,
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_tx",
        fail_tencent,
    )
    monkeypatch.setattr(
        data_provider.bs,
        "login",
        lambda: SimpleNamespace(error_code="0", error_msg="success"),
    )
    monkeypatch.setattr(data_provider.bs, "logout", lambda: None)
    monkeypatch.setattr(
        data_provider.bs,
        "query_history_k_data_plus",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    with pytest.raises(RuntimeError, match="eastmoney.*tencent"):
        data_provider.fetch_daily_bars("300043", "20250101", "20250131")


def test_fetch_daily_bars_falls_back_to_joinquant(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_em",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_tx",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        data_provider.bs,
        "login",
        lambda: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        data_provider,
        "jq",
        SimpleNamespace(
            auth=lambda username, password: (True, ""),
            get_price=lambda *args, **kwargs: pd.DataFrame(
                {
                    "open": [10.0],
                    "high": [12.0],
                    "low": [9.0],
                    "close": [11.0],
                    "volume": [10000],
                    "money": [110000],
                },
                index=pd.to_datetime(["2025-01-02"]),
            ),
        ),
    )
    monkeypatch.setattr(data_provider.settings, "joinquant_username", "test-user")
    monkeypatch.setattr(data_provider.settings, "joinquant_password", "test-password")

    result = data_provider.fetch_daily_bars("600001", "20250101", "20250131")

    assert result.iloc[0]["trade_date"] == pd.Timestamp("2025-01-02").date()
    assert result.iloc[0]["close"] == 11.0
    assert result.iloc[0]["volume"] == 10000
    assert result.attrs["data_source"] == "joinquant"
    assert "聚宽" in result.attrs["data_source_warning"]


def test_fetch_daily_bars_falls_back_to_baostock(monkeypatch):
    received = {}
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_em",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("rate limited")),
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_tx",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        data_provider.bs,
        "login",
        lambda: SimpleNamespace(error_code="0", error_msg="success"),
    )
    monkeypatch.setattr(data_provider.bs, "logout", lambda: None)

    def fake_baostock_history(code, fields, **kwargs):
        received.update(code=code, fields=fields, **kwargs)
        return FakeBaoStockResult(
            ["date", "open", "high", "low", "close", "volume", "amount", "pctChg"],
            [["2025-01-02", "10", "12", "9", "11", "10000", "110000", "10"]],
        )

    monkeypatch.setattr(
        data_provider.bs,
        "query_history_k_data_plus",
        fake_baostock_history,
    )

    result = data_provider.fetch_daily_bars("600001", "20250101", "20250131")

    assert received == {
        "code": "sh.600001",
        "fields": "date,open,high,low,close,volume,amount,pctChg",
        "start_date": "2025-01-01",
        "end_date": "2025-01-31",
        "frequency": "d",
        "adjustflag": "2",
    }
    assert result.iloc[0]["trade_date"] == pd.Timestamp("2025-01-02").date()
    assert result.iloc[0]["volume"] == 100
    assert result.iloc[0]["pct_change"] == 10
    assert result.attrs["data_source"] == "baostock"
    assert "BaoStock" in result.attrs["data_source_warning"]


def test_fetch_intraday_bars_normalizes_eastmoney_minutes(monkeypatch):
    received = {}

    def fake_intraday_history(**kwargs):
        received.update(kwargs)
        return pd.DataFrame(
            {
                "时间": ["2025-01-02 09:45:00", "2025-01-02 09:30:00"],
                "开盘": ["10.1", "10.0"],
                "收盘": ["10.2", "10.1"],
                "最高": ["10.3", "10.2"],
                "最低": ["10.0", "9.9"],
                "成交量": ["200", "100"],
                "成交额": ["2040", "1010"],
            }
        )

    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_min_em",
        fake_intraday_history,
    )

    result = data_provider.fetch_intraday_bars(
        "600001",
        "15",
        "2025-01-01 09:30:00",
        "2025-01-03 15:00:00",
    )

    assert received == {
        "symbol": "600001",
        "period": "15",
        "start_date": "2025-01-01 09:30:00",
        "end_date": "2025-01-03 15:00:00",
        "adjust": data_provider.settings.akshare_adjust,
    }
    assert result["trade_time"].tolist() == [
        pd.Timestamp("2025-01-02 09:30:00"),
        pd.Timestamp("2025-01-02 09:45:00"),
    ]
    assert result["volume"].tolist() == [100, 200]
    assert result.attrs["period_minutes"] == 15
    assert result.attrs["data_source"] == "eastmoney"


def test_fetch_intraday_bars_falls_back_to_baostock(monkeypatch):
    received = {}
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_min_em",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        data_provider.bs,
        "login",
        lambda: SimpleNamespace(error_code="0", error_msg="success"),
    )
    monkeypatch.setattr(data_provider.bs, "logout", lambda: None)

    def fake_baostock_history(code, fields, **kwargs):
        received.update(code=code, fields=fields, **kwargs)
        return FakeBaoStockResult(
            ["date", "time", "open", "high", "low", "close", "volume", "amount"],
            [
                ["2025-01-02", "20250102093000000", "10", "10.3", "9.9", "10.2", "1000", "10200"],
                ["2025-01-02", "20250102103000000", "10.2", "10.4", "10.1", "10.3", "2000", "20600"],
            ],
        )

    monkeypatch.setattr(
        data_provider.bs,
        "query_history_k_data_plus",
        fake_baostock_history,
    )

    result = data_provider.fetch_intraday_bars(
        "600001",
        "60",
        "2025-01-02 09:30:00",
        "2025-01-02 10:30:00",
    )

    assert received == {
        "code": "sh.600001",
        "fields": "date,time,open,high,low,close,volume,amount",
        "start_date": "2025-01-02",
        "end_date": "2025-01-02",
        "frequency": "60",
        "adjustflag": "2",
    }
    assert result["trade_time"].tolist() == [
        pd.Timestamp("2025-01-02 09:30:00"),
        pd.Timestamp("2025-01-02 10:30:00"),
    ]
    assert result["volume"].tolist() == [10, 20]
    assert result.attrs["data_source"] == "baostock"
    assert "东方财富" in result.attrs["data_source_warning"]


def test_fetch_intraday_bars_reports_when_all_sources_fail(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_min_em",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("rate limited")),
    )
    monkeypatch.setattr(
        data_provider.bs,
        "login",
        lambda: SimpleNamespace(error_code="0", error_msg="success"),
    )
    monkeypatch.setattr(data_provider.bs, "logout", lambda: None)
    monkeypatch.setattr(
        data_provider.bs,
        "query_history_k_data_plus",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    with pytest.raises(data_provider.IntradayDataUnavailableError, match="eastmoney.*baostock"):
        data_provider.fetch_intraday_bars("600001", "60")


def test_fetch_intraday_bars_rejects_unsupported_period():
    with pytest.raises(ValueError, match="period must be"):
        data_provider.fetch_intraday_bars("600001", "30")


def test_push2_rate_limit_skips_other_eastmoney_calls_and_uses_tencent(monkeypatch):
    eastmoney_name_calls = []
    eastmoney_daily_calls = []
    eastmoney_index_calls = []
    tencent_daily_calls = []
    tencent_index_calls = []

    def fail_push2(**kwargs):
        eastmoney_name_calls.append(kwargs)
        raise RuntimeError("push2 行情服务器断开了连接")

    monkeypatch.setattr(data_provider.ak, "stock_individual_info_em", fail_push2)
    with pytest.raises(data_provider.EastmoneyCircuitOpenError, match="5分"):
        data_provider.fetch_stock_name("300043")

    def fail_if_daily_requested(**kwargs):
        eastmoney_daily_calls.append(kwargs)
        raise AssertionError("Eastmoney should be skipped during cooldown")

    def tencent_daily(**kwargs):
        tencent_daily_calls.append(kwargs)
        return pd.DataFrame(
            {
                "date": ["2025-01-02"],
                "open": [10.0],
                "close": [10.5],
                "high": [11.0],
                "low": [9.5],
                "volume": [1000],
                "amount": [10500],
                "turnover": [0.01],
            }
        )

    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_hist_em",
        fail_if_daily_requested,
    )
    monkeypatch.setattr(data_provider.ak, "stock_zh_a_hist_tx", tencent_daily)
    daily = data_provider.fetch_daily_bars(
        "300043",
        start_date="20250101",
        end_date="20250131",
    )

    def fail_if_index_requested(**kwargs):
        eastmoney_index_calls.append(kwargs)
        raise AssertionError("Eastmoney should be skipped during cooldown")

    def tencent_index(**kwargs):
        tencent_index_calls.append(kwargs)
        return pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-01-03"],
                "close": [3200.0, 3210.0],
            }
        )

    monkeypatch.setattr(data_provider.ak, "index_zh_hist_em", fail_if_index_requested)
    monkeypatch.setattr(data_provider.ak, "index_zh_daily_tx", tencent_index)
    index = data_provider.fetch_market_index_bars(
        "000001",
        start_date="20250101",
        end_date="20250131",
    )

    chip_calls = []
    flow_calls = []
    monkeypatch.setattr(
        data_provider.ak,
        "stock_cyq_em",
        lambda **kwargs: chip_calls.append(kwargs),
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_fund_flow_individual_hist_em",
        lambda **kwargs: flow_calls.append(kwargs),
    )
    _, warnings = data_provider.fetch_supplemental_factors("300043")

    assert len(eastmoney_name_calls) == 1
    assert eastmoney_daily_calls == []
    assert len(tencent_daily_calls) == 1
    assert daily.attrs["data_source"] == "tencent"
    assert "东方财富疑似触发限流" in daily.attrs["data_source_warning"]
    assert eastmoney_index_calls == []
    assert len(tencent_index_calls) == 1
    assert index.attrs["data_source"] == "tencent"
    assert "东方财富疑似触发限流" in index.attrs["data_source_warning"]
    assert chip_calls == []
    assert flow_calls == []
    assert len(warnings) == 2
    assert any("筹码集中度：日线不足 20 根" in item for item in warnings)
    assert any("东方财富疑似触发限流" in item for item in warnings)


def test_eastmoney_cooldown_grows_to_forty_minutes(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(data_provider.time, "monotonic", lambda: now[0])

    def fail_rate_limit():
        raise RuntimeError("HTTP 429: too many requests")

    for cooldown in (300, 600, 1200, 2400):
        with pytest.raises(data_provider.EastmoneyCircuitOpenError):
            data_provider._call_eastmoney(fail_rate_limit)
        assert data_provider._eastmoney_cooldown_until - now[0] == cooldown
        now[0] += cooldown

    assert data_provider._call_eastmoney(lambda: "recovered") == "recovered"
    assert data_provider._eastmoney_failure_streak == 0


def test_eastmoney_calls_are_spaced_by_minimum_interval(monkeypatch):
    now = [0.0]
    request_times = []
    sleep_durations = []

    monkeypatch.setattr(data_provider.time, "monotonic", lambda: now[0])

    def fake_sleep(duration):
        sleep_durations.append(duration)
        now[0] += duration

    def fetch():
        request_times.append(now[0])
        return "ok"

    monkeypatch.setattr(data_provider.time, "sleep", fake_sleep)

    assert data_provider._call_eastmoney(fetch) == "ok"
    assert data_provider._call_eastmoney(fetch) == "ok"

    assert request_times == [0.0, data_provider._EASTMONEY_MIN_INTERVAL_SECONDS]
    assert sleep_durations == [data_provider._EASTMONEY_MIN_INTERVAL_SECONDS]


def test_fetch_market_index_bars_normalizes_eastmoney_history(monkeypatch):
    received = {}

    def fake_index_history(**kwargs):
        received.update(kwargs)
        return pd.DataFrame(
            {
                "日期": ["2025-01-02", "2025-01-03"],
                "收盘": [3200.0, 3248.0],
            }
        )

    monkeypatch.setattr(data_provider.ak, "index_zh_hist_em", fake_index_history)

    result = data_provider.fetch_market_index_bars(
        "000001",
        start_date="20250101",
        end_date="20250131",
    )

    assert received == {
        "symbol": "000001",
        "period": "daily",
        "start_date": "20250101",
        "end_date": "20250131",
    }
    assert result["trade_date"].tolist() == [
        pd.Timestamp("2025-01-02").date(),
        pd.Timestamp("2025-01-03").date(),
    ]
    assert pd.isna(result.loc[0, "pct_change"])
    assert result.loc[1, "pct_change"] == pytest.approx(1.5)
    assert result.attrs["data_source"] == "eastmoney"


def test_fetch_market_index_bars_falls_back_to_tencent(monkeypatch):
    def fail_eastmoney(**kwargs):
        raise RuntimeError("rate limited")

    received = {}

    def fake_tencent_history(**kwargs):
        received.update(kwargs)
        return pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-01-03"],
                "close": [3200.0, 3100.0],
            }
        )

    monkeypatch.setattr(data_provider.ak, "index_zh_hist_em", fail_eastmoney)
    monkeypatch.setattr(data_provider.ak, "index_zh_daily_tx", fake_tencent_history)

    result = data_provider.fetch_market_index_bars(
        "000001",
        start_date="20250101",
        end_date="20250131",
    )

    assert received == {
        "symbol": "sh000001",
        "start_date": "20250101",
        "end_date": "20250131",
    }
    assert result["pct_change"].iloc[1] == pytest.approx(-3.125)
    assert result.attrs["data_source"] == "tencent"
    assert "腾讯" in result.attrs["data_source_warning"]


def test_fetch_market_index_bars_falls_back_to_baostock(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "index_zh_hist_em",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        data_provider.ak,
        "index_zh_daily_tx",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        data_provider.bs,
        "login",
        lambda: SimpleNamespace(error_code="0", error_msg="success"),
    )
    monkeypatch.setattr(data_provider.bs, "logout", lambda: None)

    def fake_baostock_history(code, fields, **kwargs):
        assert code == "sh.000001"
        assert fields == "date,close"
        assert kwargs["frequency"] == "d"
        return FakeBaoStockResult(
            ["date", "close"],
            [["2025-01-02", "3200"], ["2025-01-03", "3248"]],
        )

    monkeypatch.setattr(
        data_provider.bs,
        "query_history_k_data_plus",
        fake_baostock_history,
    )

    result = data_provider.fetch_market_index_bars(
        "000001",
        start_date="20250101",
        end_date="20250131",
    )

    assert result["close"].tolist() == [3200, 3248]
    assert result.attrs["data_source"] == "baostock"
    assert "BaoStock" in result.attrs["data_source_warning"]


def test_fetch_stock_name_with_fallback_switches_to_tencent(monkeypatch):
    def fail_eastmoney(symbol):
        raise data_provider.EastmoneyCircuitOpenError("东方财富疑似触发限流")

    monkeypatch.setattr(data_provider, "fetch_stock_name", fail_eastmoney)
    monkeypatch.setattr(data_provider, "_fetch_stock_name_tencent", lambda symbol: "腾讯示例")

    assert data_provider.fetch_stock_name_with_fallback("300001") == "腾讯示例"


def test_fetch_stock_name_with_fallback_switches_to_sina(monkeypatch):
    def fail_eastmoney(symbol):
        raise RuntimeError("offline")

    monkeypatch.setattr(data_provider, "fetch_stock_name", fail_eastmoney)
    monkeypatch.setattr(data_provider, "_fetch_stock_name_tencent", lambda symbol: None)
    monkeypatch.setattr(data_provider, "_fetch_stock_name_sina", lambda symbol: "新浪示例")

    assert data_provider.fetch_stock_name_with_fallback("000001") == "新浪示例"


def test_fetch_stock_name_with_fallback_reports_all_errors(monkeypatch):
    monkeypatch.setattr(data_provider, "fetch_stock_name", lambda symbol: None)
    monkeypatch.setattr(data_provider, "_fetch_stock_name_tencent", lambda symbol: None)
    monkeypatch.setattr(data_provider, "_fetch_stock_name_sina", lambda symbol: None)

    with pytest.raises(ValueError, match="东方财富"):
        data_provider.fetch_stock_name_with_fallback("600519")


def test_tencent_stock_name_parses_payload(monkeypatch):
    class FakeResponse:
        text = 'v_sz300001="1~特锐德~300001~10.00";'
        encoding = "gbk"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(data_provider.requests, "get", lambda *args, **kwargs: FakeResponse())

    assert data_provider._fetch_stock_name_tencent("300001") == "特锐德"
