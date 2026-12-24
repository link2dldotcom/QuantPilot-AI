import pandas as pd
import pytest

from app.right_side_volume_pullback import (
    backtest_volume_pullback,
    prepare_daily_data,
    screen_volume_pullback_candidates,
)


def _market_bars(after_entry=()):
    dates = pd.bdate_range("2024-01-02", periods=83 + len(after_entry))
    rows = []
    for index, day in enumerate(dates[:79]):
        close = 10 + index * 0.002
        rows.append(_row(day, close - 0.01, close + 0.05, close - 0.05, close, 100_000, 2))

    previous_close = rows[-1]["close"]
    start_close = previous_close * 1.08
    rows.append(_row(dates[79], previous_close, start_close * 1.01, previous_close * 0.998,
                     start_close, 200_000, 8))

    start_high = rows[-1]["high"]
    bridge_close = start_close * 0.995
    rows.append(_row(dates[80], start_close, start_high, bridge_close - 0.02,
                     bridge_close, 100_000, 2))

    pullback_close = start_high * 0.94
    ma10 = sum(item["close"] for item in rows[-10:]) / 10
    pullback_open = pullback_close + 0.08
    pullback_low = min(pullback_close - 0.01, ma10 * 1.005)
    rows.append(_row(dates[81], pullback_open, pullback_open + 0.02, pullback_low,
                     pullback_close, 70_000, 3))

    entry_open = pullback_close * 1.001
    entry_close = pullback_close * 1.02
    rows.append(_row(dates[82], entry_open, entry_close * 1.01, entry_open * 0.99,
                     entry_close, 200_000, 5))

    for index, (open_, high, low, close, volume, turnover) in enumerate(after_entry, start=83):
        rows.append(_row(dates[index], open_, high, low, close, volume, turnover))
    return pd.DataFrame(rows)


def _row(day, open_, high, low, close, volume, turnover):
    return {
        "date": day,
        "code": "600001",
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "turnover_rate": turnover,
        "float_mv": 5_000_000_000,
        "listing_date": pd.Timestamp("2020-01-01"),
        "is_st": False,
        "is_delisting": False,
        "is_suspended": False,
        "is_limit_up": False,
        "is_limit_down": False,
    }


def test_volume_ratio_uses_previous_five_sessions():
    bars = prepare_daily_data(_market_bars())

    assert bars.iloc[79]["volume_ratio"] == pytest.approx(2.0)


def test_confirmation_enters_and_intraday_stop_closes_position():
    fixture = _market_bars()
    buy_reference = fixture.iloc[82]["close"] * 1.001
    stop_day = (
        buy_reference,
        buy_reference * 1.02,
        buy_reference * 0.93,
        buy_reference * 0.95,
        100_000,
        2,
    )
    result = backtest_volume_pullback(
        _market_bars(after_entry=[stop_day]),
        initial_capital=1_000_000,
    )

    assert result["signal_count"] == 1
    assert result["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "硬止损"
    assert result["trades"][0]["execution"] == "trigger"
    assert result["trades"][0]["return_pct"] < -6
    assert result["open_positions"] == []
    assert result["sharpe_ratio"] != 0


def test_high_turnover_stagnation_exits_on_following_open():
    fixture = _market_bars()
    buy_reference = fixture.iloc[82]["close"] * 1.001
    stagnation_day = (
        buy_reference * 1.01,
        buy_reference * 1.02,
        buy_reference * 1.005,
        buy_reference * 1.01,
        600_000,
        13,
    )
    next_open = buy_reference * 1.015
    next_day = (
        next_open,
        next_open * 1.01,
        next_open * 0.99,
        next_open,
        100_000,
        2,
    )
    result = backtest_volume_pullback(
        _market_bars(after_entry=[stagnation_day, next_day]),
    )

    assert result["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "高位放量滞涨"
    assert result["trades"][0]["exit_date"] == pd.bdate_range("2024-01-02", periods=85)[-1].date().isoformat()
    assert result["trades"][0]["execution"] == "open"


def test_breakeven_stop_activates_after_profit_threshold_is_seen():
    fixture = _market_bars()
    buy_reference = fixture.iloc[82]["close"] * 1.001
    activation_day = (
        buy_reference * 1.01,
        buy_reference * 1.12,
        buy_reference * 1.00,
        buy_reference * 1.08,
        100_000,
        2,
    )
    protection_day = (
        buy_reference * 1.01,
        buy_reference * 1.02,
        buy_reference * 1.004,
        buy_reference * 1.01,
        100_000,
        2,
    )
    result = backtest_volume_pullback(
        _market_bars(after_entry=[activation_day, protection_day]),
    )

    assert result["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "保本止损"


def test_eighteen_percent_target_exits_at_target_price():
    fixture = _market_bars()
    buy_reference = fixture.iloc[82]["close"] * 1.001
    target_day = (
        buy_reference * 1.04,
        buy_reference * 1.25,
        buy_reference * 1.03,
        buy_reference * 1.10,
        100_000,
        2,
    )
    result = backtest_volume_pullback(_market_bars(after_entry=[target_day]))

    assert result["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "目标止盈18%"
    assert result["trades"][0]["sell_price"] == pytest.approx(
        result["trades"][0]["buy_price"] * 1.18 * 0.999,
        abs=0.0001,
    )


def test_time_stop_schedules_exit_for_next_open():
    fixture = _market_bars()
    buy_reference = fixture.iloc[82]["close"] * 1.001
    quiet_days = [
        (
            buy_reference,
            buy_reference * 1.02,
            buy_reference * 0.99,
            buy_reference * 1.02,
            100_000,
            2,
        )
        for _ in range(5)
    ]
    next_open = buy_reference * 1.01
    quiet_days.append(
        (
            next_open,
            next_open * 1.01,
            next_open * 0.99,
            next_open,
            100_000,
            2,
        )
    )
    result = backtest_volume_pullback(_market_bars(after_entry=quiet_days))

    assert result["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "时间止损"
    assert result["trades"][0]["execution"] == "open"


def test_stock_pool_filters_st_symbols_at_signal_time():
    bars = _market_bars()
    bars.loc[bars["date"] == pd.Timestamp("2024-04-22"), "is_st"] = True

    result = backtest_volume_pullback(bars)

    assert result["signal_count"] == 0
    assert result["trade_count"] == 0


def test_missing_point_in_time_universe_fields_are_rejected():
    bars = _market_bars().drop(columns="float_mv")

    with pytest.raises(ValueError, match="float_mv"):
        backtest_volume_pullback(bars)


def test_local_pool_backtest_skips_and_reports_unavailable_universe_filters():
    unavailable_fields = [
        "float_mv",
        "listing_date",
        "is_st",
        "is_delisting",
        "is_suspended",
        "is_limit_up",
        "is_limit_down",
    ]
    bars = _market_bars(after_entry=[
        (10.0, 10.2, 9.9, 10.1, 100_000, 2),
    ]).drop(columns=unavailable_fields)

    result = backtest_volume_pullback(
        bars,
        allow_missing_universe_fields=True,
    )

    assert result["signal_count"] == 1
    assert len(result["skipped_filters"]) == len(unavailable_fields)
    assert "历史流通市值 30亿–150亿元" in result["skipped_filters"]
    assert "ST股票过滤" in result["skipped_filters"]


def test_screener_returns_latest_confirmed_signal_and_omits_stale_buy_signal():
    bars = _market_bars()
    later_day = pd.Timestamp(bars.iloc[-1]["date"]) + pd.offsets.BDay(1)
    later_row = _row(
        later_day,
        10.0,
        10.2,
        9.9,
        10.1,
        100_000,
        2,
    )
    bars = pd.concat([bars, pd.DataFrame([later_row])], ignore_index=True)
    bars["float_mv"] = 1
    bars["listing_date"] = pd.Timestamp("2024-04-20")
    for column in ("is_st", "is_delisting", "is_suspended", "is_limit_up", "is_limit_down"):
        bars[column] = True

    result = screen_volume_pullback_candidates(bars)

    assert result["as_of_date"] == bars.iloc[-1]["date"].date().isoformat()
    assert len(result["candidates"]) == 1
    assert result["buyable_count"] == 1
    assert result["watch_count"] == 0
    candidate = result["candidates"][0]
    assert candidate["status"] == "buyable"
    assert candidate["signal_date"] == "2024-04-25"
    assert candidate["execution_date"] == result["as_of_date"]
    assert candidate["code"] == "600001"
    assert 0.3 <= candidate["volume_ratio"] <= 1.0
    assert 1.5 <= candidate["turnover_rate"] <= 7.5
    assert "skipped_filters" not in result

    later_bar = {
        key: value
        for key, value in _row(
            bars.iloc[-1]["date"] + pd.offsets.BDay(1),
            10.2,
            10.3,
            10.1,
            10.2,
            100_000,
            2,
        ).items()
        if key not in {
            "float_mv",
            "listing_date",
            "is_st",
            "is_delisting",
            "is_suspended",
            "is_limit_up",
            "is_limit_down",
        }
    }
    stale_result = screen_volume_pullback_candidates(
        pd.concat([bars, pd.DataFrame([later_bar])], ignore_index=True)
    )
    assert stale_result["candidates"] == []


def test_screener_marks_latest_pullback_setup_as_watch():
    bars = _market_bars().iloc[:-1].copy()

    result = screen_volume_pullback_candidates(bars)

    assert result["buyable_count"] == 0
    assert result["watch_count"] == 1
    assert result["candidates"][0]["status"] == "watch"
    assert result["candidates"][0]["signal_date"] == result["as_of_date"]


def test_backtest_uses_pre_start_bars_only_as_indicator_warmup():
    bars = _market_bars(after_entry=[
        (10.0, 10.2, 9.9, 10.1, 100_000, 2),
    ])
    start_date = bars.iloc[82]["date"].date().isoformat()

    result = backtest_volume_pullback(bars, trade_start_date=start_date)

    assert result["signal_count"] == 1
    assert result["equity_curve"][0]["date"] == start_date
    assert result["open_positions"][0]["entry_date"] == bars.iloc[83]["date"].date().isoformat()


def test_portfolio_limits_holdings_and_single_name_weight():
    bars = pd.concat(
        [
            _market_bars(after_entry=[
                (10.0, 10.2, 9.9, 10.1, 100_000, 2),
            ]).assign(code=f"60000{index}")
            for index in range(1, 7)
        ],
        ignore_index=True,
    )
    result = backtest_volume_pullback(bars, initial_capital=1_000_000)

    assert result["signal_count"] == 6
    assert len(result["open_positions"]) == 5
    assert [position["code"] for position in result["open_positions"]] == [
        "600001", "600002", "600003", "600004", "600005",
    ]
    assert all(
        position["quantity"] * position["buy_price"] * 1.00025 <= 200_000
        for position in result["open_positions"]
    )
