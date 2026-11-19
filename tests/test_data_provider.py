from datetime import datetime, timedelta, timezone

import pandas as pd

from app import data_provider


def test_latest_completed_daily_end_date_uses_china_market_close_time():
    china_timezone = timezone(timedelta(hours=8))

    before_close = datetime(2026, 11, 19, 10, 52, tzinfo=china_timezone)
    after_close = datetime(2026, 11, 19, 15, 5, tzinfo=china_timezone)
    utc_after_close = datetime(2026, 11, 19, 7, 5, tzinfo=timezone.utc)

    assert data_provider.latest_completed_daily_end_date(before_close) == "20261118"
    assert data_provider.latest_completed_daily_end_date(after_close) == "20261119"
    assert data_provider.latest_completed_daily_end_date(utc_after_close) == "20261119"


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
