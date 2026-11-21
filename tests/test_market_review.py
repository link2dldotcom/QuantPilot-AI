from datetime import date

import pandas as pd

from app import services


def test_market_review_aligns_prior_us_session_with_a_share_trade_date(monkeypatch):
    observed_a_share_requests = []
    a_share_codes = ("000001", "399001", "399006", "000300")
    us_changes = {".INX": 1.0, ".IXIC": 2.0, ".DJI": 0.0}

    def fake_fetch_market_index_bars(code, start_date, end_date):
        observed_a_share_requests.append((code, start_date, end_date))
        if code == "399006":
            raise RuntimeError("index temporarily unavailable")
        return pd.DataFrame(
            {
                "trade_date": [date(2026, 11, 19), date(2026, 11, 20)],
                "close": [100.0, 101.0],
                "pct_change": [-0.5, 0.5],
            }
        )

    def fake_fetch_us_index_bars(symbol):
        if symbol == ".DJI":
            raise RuntimeError("US index temporarily unavailable")
        frame = pd.DataFrame(
            {
                "trade_date": [date(2026, 11, 18), date(2026, 11, 19)],
                "close": [100.0, 101.0],
                "pct_change": [0.0, us_changes[symbol]],
            }
        )
        frame.attrs["data_source"] = "sina"
        return frame

    monkeypatch.setattr(
        services, "latest_completed_daily_end_date", lambda: "20261120"
    )
    monkeypatch.setattr(
        services, "fetch_market_index_bars", fake_fetch_market_index_bars
    )
    monkeypatch.setattr(services, "fetch_us_index_bars", fake_fetch_us_index_bars)
    result = services.market_review_report()

    assert result["trade_date"] == "2026-11-20"
    assert result["us_session_date"] == "2026-11-19"
    assert result["us_average_pct_change"] == 1.5
    assert result["a_share_benchmark_pct_change"] == 0.5
    assert result["relative_change_pct_points"] == -1.0
    assert "market_breadth" not in result
    assert [item["symbol"] for item in result["us_indices"]] == [".INX", ".IXIC"]
    assert len(result["a_share_indices"]) == len(a_share_codes) - 1
    assert {error["symbol"] for error in result["errors"]} == {".DJI", "399006"}
    assert observed_a_share_requests[0] == ("000001", "20261021", "20261120")
