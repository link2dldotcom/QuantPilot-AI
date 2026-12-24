from __future__ import annotations

import pandas as pd
import pytest

from app.left_side_strategy import analyze_left_side, backtest_left_side

FIRST_SIGNAL_INDEX = 90
PANIC_INDEX = 98


def _frame(closes: list[float], volumes: list[float], *, hard_stop: bool = False) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=len(closes))
    rows = []
    for index, (close, volume) in enumerate(zip(closes, volumes)):
        open_price = closes[index - 1] if index else close
        high = max(open_price, close) * 1.005
        low = min(open_price, close) * 0.995
        if index == PANIC_INDEX:
            # 极端恐慌日：长下影线（下影占振幅 60% 以上）
            open_price, high, low = 6.52, 6.62, 6.30
        if hard_stop and index > PANIC_INDEX:
            open_price = closes[index - 1]
        rows.append({
            "trade_date": dates[index],
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        })
    return pd.DataFrame(rows)


def _scenario(hard_stop: bool = False) -> pd.DataFrame:
    closes = [10.0] * 70
    volumes = [1_000_000.0] * 70

    price = 10.0
    for _ in range(20):
        price = round(price - 0.125, 3)
        closes.append(price)
        volumes.append(1_200_000.0)

    # 缩量阴跌：抛压衰竭，触发首笔 30%
    closes += [7.45, 7.40]
    volumes += [400_000.0, 380_000.0]

    # 二次急跌：较首笔再跌 6% 以上
    closes += [7.20, 7.00, 6.90, 6.86]
    volumes += [900_000.0, 950_000.0, 900_000.0, 880_000.0]

    # 极端恐慌：长下影线
    closes += [6.70, 6.52, 6.50]
    volumes += [860_000.0, 840_000.0, 820_000.0]

    if hard_stop:
        closes += [6.45, 6.40, 6.35, 6.30]
        volumes += [900_000.0, 900_000.0, 900_000.0, 900_000.0]
    else:
        closes += [6.80, 7.20, 7.60, 8.00, 8.40, 8.80, 9.10]
        volumes += [900_000.0, 1_000_000.0, 1_100_000.0, 1_200_000.0, 1_300_000.0, 1_400_000.0, 1_500_000.0]

    return _frame(closes, volumes, hard_stop=hard_stop)


def test_first_entry_detects_oversold_resonance():
    frame = _scenario().iloc[: FIRST_SIGNAL_INDEX + 1]
    result = analyze_left_side(frame, symbol="000001")

    assert result["state"]["stage"] == "first_entry_ready"
    assert result["signal"]["action"] == "buy_first"
    stage_one = result["checks"][0]["items"]
    assert all(item["passed"] is True for item in stage_one)
    assert result["plan"]["tranche_ratios"] == [0.3, 0.4, 0.3]


def test_pyramid_builds_three_tranches_then_takes_profit():
    result = backtest_left_side(_scenario(), symbol="000001")

    actions = [entry["action"] for entry in result["signal_log"]]
    assert "buy" in actions
    assert "add2" in actions
    assert "add3" in actions
    assert actions.index("buy") < actions.index("add2") < actions.index("add3")

    reasons = [trade["exit_reason"] for trade in result["trades"]]
    assert reasons == ["第一止盈", "第二止盈"]
    assert result["trades"][0]["tranches"] == 3
    assert result["trades"][0]["quantity"] == result["trades"][1]["quantity"]
    assert result["trade_count"] == 2


def test_hard_stop_after_full_position():
    result = backtest_left_side(_scenario(hard_stop=True), symbol="000001")

    reasons = [trade["exit_reason"] for trade in result["trades"]]
    assert reasons == ["系统性破位止损"]
    assert result["trades"][0]["tranches"] == 3
    assert result["trades"][0]["pnl"] < 0


def test_analysis_reports_position_state_and_chart():
    frame = _scenario(hard_stop=True).iloc[:100]
    result = analyze_left_side(frame, symbol="000001")

    assert result["state"]["tranche_count"] >= 3
    assert result["state"]["avg_cost"] is not None
    assert result["signal"]["action"] in {"hold", "sell"}
    assert result["chart"]["points"]
    assert result["plan"]["stop_price"] is not None


def test_entry_modes_separate_boll_and_bias():
    frame = _scenario()
    combined = analyze_left_side(frame.iloc[: FIRST_SIGNAL_INDEX + 1], entry_mode="combined")
    boll = analyze_left_side(frame.iloc[: FIRST_SIGNAL_INDEX + 1], entry_mode="boll")
    bias = analyze_left_side(frame.iloc[: FIRST_SIGNAL_INDEX + 1], entry_mode="bias")
    assert combined["entry_mode"] == "combined"
    assert boll["entry_mode"] == "boll"
    assert bias["entry_mode"] == "bias"
    assert "BOLL" in boll["checks"][0]["items"][0]["label"]
    assert "BIAS" in bias["checks"][0]["items"][0]["label"]


def test_insufficient_bars_rejected():
    with pytest.raises(ValueError, match="至少需要"):
        analyze_left_side(_scenario().iloc[:60], symbol="000001")


def test_parameters_out_of_range_rejected():
    frame = _scenario()
    with pytest.raises(ValueError, match="bias_threshold"):
        analyze_left_side(frame, bias_threshold=-0.5)
    with pytest.raises(ValueError, match="max_loss_pct"):
        backtest_left_side(frame, max_loss_pct=0.3)
    with pytest.raises(ValueError, match="max_hold_days"):
        backtest_left_side(frame, max_hold_days=5)
