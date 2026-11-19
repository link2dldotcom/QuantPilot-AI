import pandas as pd

from app.market_filter import add_market_buy_filter, market_filter_check


def _stock_bars(dates):
    return pd.DataFrame(
        {
            "trade_date": dates,
            "close": [10.0] * len(dates),
        }
    )


def test_market_filter_allows_mild_index_decline_below_ma20():
    dates = pd.bdate_range("2025-01-01", periods=23).date
    index_bars = pd.DataFrame(
        {
            "trade_date": dates,
            "close": [100.0] * 20 + [98.0, 97.0, 95.0],
        }
    )

    result = add_market_buy_filter(_stock_bars(dates), index_bars)

    assert result.loc[20, "market_buy_allowed"] == False
    assert result.loc[21, "market_index_close"] < result.loc[21, "market_index_ma20"]
    assert result.loc[21, "market_index_pct_change"] > -1.5
    assert result.loc[21, "market_buy_allowed"] == True
    assert market_filter_check(result.iloc[21])["passed"] is True
    assert result.loc[22, "market_buy_allowed"] == False


def test_market_filter_allows_index_above_ma20_despite_larger_drop():
    dates = pd.bdate_range("2025-01-01", periods=22).date
    index_bars = pd.DataFrame(
        {
            "trade_date": dates,
            "close": [90.0] * 20 + [100.0, 98.0],
        }
    )

    result = add_market_buy_filter(_stock_bars(dates), index_bars)

    assert result.loc[21, "market_index_pct_change"] < -1.5
    assert result.loc[21, "market_index_close"] > result.loc[21, "market_index_ma20"]
    assert result.loc[21, "market_buy_allowed"] == True


def test_market_filter_blocks_buys_when_index_data_is_missing():
    dates = pd.bdate_range("2025-01-01", periods=22).date
    result = add_market_buy_filter(_stock_bars(dates), None)

    assert not result["market_buy_allowed"].any()
    check = market_filter_check(result.iloc[-1])
    assert check["passed"] is False
    assert "暂停新买入" in check["description"]

    missing_latest_day = add_market_buy_filter(
        _stock_bars(dates),
        pd.DataFrame({"trade_date": dates[:-1], "close": [100.0] * 21}),
    )
    assert missing_latest_day.iloc[-1]["market_buy_allowed"] == False
