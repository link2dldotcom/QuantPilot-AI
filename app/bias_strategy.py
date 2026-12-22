"""BIAS (price-to-moving-average deviation) analysis and single-symbol backtest."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.long_term_strategy import (
    LOT_SIZE,
    _annualised,
    _max_drawdown,
    _profit_factor,
    _win_rate,
    add_long_term_indicators,
)

STRATEGY_NAME = "bias"
MIN_DAILY_BARS = 30
CHART_BARS = 120
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
BIAS_PERIODS = (6, 12, 24)
BIAS_SIGNAL_NAMES = {
    "BIAS_OVERSOLD": "负乖离率超跌观察",
    "BIAS_PULLBACK": "上涨趋势中的乖离回踩",
    "BIAS_DIVERGENCE": "BIAS底背离预警",
}
BIAS_SIGNAL_KEYS = tuple(BIAS_SIGNAL_NAMES)
ExitRule = Literal["bias_target", "ma20_break"]


def add_bias_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Calculate BIAS values and causal context fields from normalized daily bars."""
    data = add_long_term_indicators(bars)
    for period in BIAS_PERIODS:
        moving_average = data["close"].rolling(period, min_periods=period).mean()
        data[f"bias{period}"] = (data["close"] - moving_average) / moving_average * 100

    data["ma20_slope_pct"] = (
        data["ma20"] / data["ma20"].shift(5).replace(0, np.nan) - 1
    ) * 100
    data["prev_volume_ma5"] = (
        data["volume"].shift(1).rolling(5, min_periods=5).mean()
    )
    data["prev_high10"] = data["close"].shift(1).rolling(10, min_periods=10).max()
    data["low_volume_pullback"] = (
        (data["close"] < data["close"].shift(1))
        & (data["volume"] <= data["prev_volume_ma5"])
    )
    if "turnover_rate" in data.columns:
        data["turnover_rate"] = pd.to_numeric(data["turnover_rate"], errors="coerce")
    else:
        data["turnover_rate"] = np.nan
    return data


def _confirmed_swing_lows(data: pd.DataFrame, bias_period: int) -> list[dict[str, Any]]:
    """Return swing lows with their right-side confirmation index, never their future value."""
    lows = data["low"].to_numpy(dtype=float)
    bias = data[f"bias{bias_period}"].to_numpy(dtype=float)
    pivots = []
    first = PIVOT_LEFT
    last = len(data) - PIVOT_RIGHT
    for index in range(first, last):
        left = lows[index - PIVOT_LEFT:index]
        right = lows[index + 1:index + PIVOT_RIGHT + 1]
        if lows[index] < np.min(left) and lows[index] <= np.min(right):
            if math.isfinite(bias[index]):
                pivots.append({
                    "index": index,
                    "confirmation_index": index + PIVOT_RIGHT,
                    "trade_date": data.iloc[index]["trade_date"],
                    "price": float(lows[index]),
                    "bias": float(bias[index]),
                })
    return pivots


def _number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _signal(
    status: str,
    checks: list[dict[str, Any]],
    reason: str,
    *,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "title": {"confirmed": "确认条件齐备", "watch": "观察中", "inactive": "未触发"}[status],
        "reason": reason,
        "checks": checks,
        "evidence": evidence or {},
    }


def _evaluate_signals(
    data: pd.DataFrame,
    index: int,
    bias_period: int,
    confirmed_pivots: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    row = data.iloc[index]
    previous = data.iloc[index - 1] if index > 0 else None
    close = _number(row.get("close"))
    ma5 = _number(row.get("ma5"))
    ma20 = _number(row.get("ma20"))
    ma20_slope = _number(row.get("ma20_slope_pct"))
    bias6 = _number(row.get("bias6"))
    bias12 = _number(row.get("bias12"))
    prev_volume_ma5 = _number(row.get("prev_volume_ma5"))
    volume = _number(row.get("volume"))
    previous_bias6 = _number(previous.get("bias6")) if previous is not None else None
    bias6_turn_up = (
        bias6 is not None and previous_bias6 is not None and bias6 > previous_bias6
    )
    volume_expands = (
        volume is not None
        and prev_volume_ma5 is not None
        and prev_volume_ma5 > 0
        and volume > prev_volume_ma5
    )
    price_above_ma5 = close is not None and ma5 is not None and close > ma5
    trend_failure = (
        close is not None
        and ma20 is not None
        and ma20_slope is not None
        and close < ma20
        and ma20_slope < 0
    )

    oversold_observation = (
        bias6 is not None
        and bias12 is not None
        and bias6 <= -5
        and bias12 <= -7
    )
    oversold_checks = [
        _check("BIAS6 ≤ -5%", bias6 is not None and bias6 <= -5, f"当前 {bias6:.2f}%" if bias6 is not None else "数据不足"),
        _check("BIAS12 ≤ -7%", bias12 is not None and bias12 <= -7, f"当前 {bias12:.2f}%" if bias12 is not None else "数据不足"),
        _check("BIAS6 从低位拐头向上", bias6_turn_up, f"前值 {previous_bias6:.2f}% → 当前 {bias6:.2f}%" if bias6 is not None and previous_bias6 is not None else "数据不足"),
        _check("收盘重新站上 MA5", price_above_ma5, f"收盘 {_fmt(close)} / MA5 {_fmt(ma5)}"),
        _check("反弹成交量高于此前5日均量", volume_expands, f"成交量 {_fmt(volume, 0)} / 前5日均量 {_fmt(prev_volume_ma5, 0)}"),
        _check("未同时处于 MA20 下行且收盘在 MA20 下方", not trend_failure, f"收盘 {_fmt(close)} / MA20 {_fmt(ma20)} / MA20斜率 {_fmt(ma20_slope)}%"),
    ]
    oversold_confirmed = (
        oversold_observation
        and bias6_turn_up
        and price_above_ma5
        and volume_expands
        and not trend_failure
    )
    oversold_status = (
        "confirmed" if oversold_confirmed
        else "watch" if oversold_observation
        else "inactive"
    )
    oversold = _signal(
        oversold_status,
        oversold_checks,
        "乖离达到超跌观察阈值；仍须等待价格与成交量确认，且下跌趋势风险不能仅凭低乖离排除。"
        if oversold_observation else "BIAS6 与 BIAS12 尚未同时进入文档所列的超跌观察区。",
    )

    trend_up = (
        ma20_slope is not None
        and ma20_slope > 0
    )
    price_holds_ma20 = close is not None and ma20 is not None and close >= ma20
    pullback_bias = bias6 is not None and -3 <= bias6 <= 2
    prior_high = _number(row.get("prev_high10"))
    price_pulled_back = close is not None and prior_high is not None and close < prior_high
    recent_start = max(0, index - 5)
    recent_pullback = bool(
        index > recent_start
        and data["low_volume_pullback"].iloc[recent_start:index].fillna(False).any()
    )
    pullback_observation = (
        trend_up and price_holds_ma20 and pullback_bias and price_pulled_back and recent_pullback
    )
    ma20_not_falling = ma20_slope is not None and ma20_slope >= 0
    pullback_checks = [
        _check("MA20向上运行", trend_up, f"5日斜率 {_fmt(ma20_slope)}%"),
        _check("收盘保持在 MA20 附近或上方", price_holds_ma20, f"收盘 {_fmt(close)} / MA20 {_fmt(ma20)}"),
        _check("BIAS6 接近零或轻微负值（-3% 至 +2%）", pullback_bias, f"当前 {_fmt(bias6)}%"),
        _check("近10日高点后出现回撤", price_pulled_back, f"收盘 {_fmt(close)} / 前10日高点 {_fmt(prior_high)}"),
        _check("近期下跌日成交量收缩", recent_pullback, "检查最近5日内的回调日与此前5日均量"),
        _check("BIAS6 拐头向上", bias6_turn_up, f"前值 {_fmt(previous_bias6)}% → 当前 {_fmt(bias6)}%"),
        _check("收盘重新站上 MA5", price_above_ma5, f"收盘 {_fmt(close)} / MA5 {_fmt(ma5)}"),
        _check("确认日成交量高于此前5日均量", volume_expands, f"成交量 {_fmt(volume, 0)} / 前5日均量 {_fmt(prev_volume_ma5, 0)}"),
        _check("MA20未向下拐头", ma20_not_falling, f"5日斜率 {_fmt(ma20_slope)}%"),
    ]
    pullback_confirmed = (
        pullback_observation
        and bias6_turn_up
        and price_above_ma5
        and volume_expands
        and ma20_not_falling
    )
    pullback_status = (
        "confirmed" if pullback_confirmed
        else "watch" if pullback_observation
        else "inactive"
    )
    pullback = _signal(
        pullback_status,
        pullback_checks,
        "上升趋势回踩观察条件齐备；仅在乖离拐头、站回MA5且成交量确认后标记确认。"
        if pullback_observation else "趋势、回调、轻微负乖离或缩量条件尚未同时满足。",
    )

    pivots = [
        pivot for pivot in confirmed_pivots
        if pivot["confirmation_index"] <= index
    ]
    divergence = False
    pivot_evidence: dict[str, Any] = {}
    if len(pivots) >= 2:
        first, second = pivots[-2:]
        divergence = second["price"] < first["price"] and second["bias"] > first["bias"]
        pivot_evidence = {
            "first_low": {
                "trade_date": pd.Timestamp(first["trade_date"]).date().isoformat(),
                "price": round(first["price"], 3),
                "bias": round(first["bias"], 3),
            },
            "second_low": {
                "trade_date": pd.Timestamp(second["trade_date"]).date().isoformat(),
                "confirmed_at": pd.Timestamp(data.iloc[second["confirmation_index"]]["trade_date"]).date().isoformat(),
                "price": round(second["price"], 3),
                "bias": round(second["bias"], 3),
            },
        }
    previous_ma5 = _number(previous.get("ma5")) if previous is not None else None
    ma5_not_falling = ma5 is not None and previous_ma5 is not None and ma5 >= previous_ma5
    divergence_checks = [
        _check(
            f"已确认的两个波段低点中，价格创新低而 BIAS{bias_period} 未创新低",
            divergence,
            (
                f"价格 {_fmt(pivots[-2]['price'])} → {_fmt(pivots[-1]['price'])}；"
                f"BIAS {_fmt(pivots[-2]['bias'])}% → {_fmt(pivots[-1]['bias'])}%"
                if divergence else "尚无符合条件的已确认波段低点组合"
            ),
        ),
        _check("收盘放量突破 MA5", price_above_ma5 and volume_expands, f"收盘 {_fmt(close)} / MA5 {_fmt(ma5)}"),
        _check("MA5走平或向上", ma5_not_falling, f"MA5 {_fmt(previous_ma5)} → {_fmt(ma5)}"),
    ]
    divergence_confirmed = divergence and price_above_ma5 and volume_expands and ma5_not_falling
    divergence_status = (
        "confirmed" if divergence_confirmed
        else "watch" if divergence
        else "inactive"
    )
    divergence_signal = _signal(
        divergence_status,
        divergence_checks,
        "底背离只作预警；波段低点已由右侧3根日线确认，价格与成交量突破条件仍须独立检查。"
        if divergence else "未发现已确认的价格与BIAS底背离组合。",
        evidence=pivot_evidence,
    )
    return {
        "BIAS_OVERSOLD": oversold,
        "BIAS_PULLBACK": pullback,
        "BIAS_DIVERGENCE": divergence_signal,
    }


def _fmt(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _score_factors(data: pd.DataFrame, index: int, signals: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row = data.iloc[index]
    previous = data.iloc[index - 1] if index > 0 else None
    bias6 = _number(row.get("bias6"))
    bias12 = _number(row.get("bias12"))
    ma5 = _number(row.get("ma5"))
    ma20 = _number(row.get("ma20"))
    ma20_slope = _number(row.get("ma20_slope_pct"))
    close = _number(row.get("close"))
    open_ = _number(row.get("open"))
    volume = _number(row.get("volume"))
    prev_volume_ma5 = _number(row.get("prev_volume_ma5"))
    volume_ratio = _number(row.get("volume_ratio"))
    turnover = _number(row.get("turnover_rate"))
    previous_turnover = _number(previous.get("turnover_rate")) if previous is not None else None
    previous_close = _number(previous.get("close")) if previous is not None else None

    oversold_zone = bias6 is not None and bias12 is not None and bias6 <= -5 and bias12 <= -7
    pullback_zone = bias6 is not None and -3 <= bias6 <= 2
    turning_up = (
        bias6 is not None
        and previous is not None
        and _number(previous.get("bias6")) is not None
        and bias6 > _number(previous.get("bias6"))
    )
    factor_bias = (15 if oversold_zone or pullback_zone else 0) + (10 if turning_up else 0)
    factor_trend = (
        (15 if ma20_slope is not None and ma20_slope > 0 else 0)
        + (10 if ma5 is not None and ma20 is not None and ma5 > ma20 else 0)
    )
    recent_start = max(0, index - 5)
    contracted = bool(
        index > recent_start
        and data["low_volume_pullback"].iloc[recent_start:index].fillna(False).any()
    )
    volume_up = (
        volume is not None
        and prev_volume_ma5 is not None
        and prev_volume_ma5 > 0
        and volume > prev_volume_ma5
        and close is not None
        and previous_close is not None
        and close > previous_close
    )
    factor_volume = (10 if contracted else 0) + (10 if volume_up else 0)
    turnover_available = (
        turnover is not None
        and previous_turnover is not None
        and volume_ratio is not None
    )
    factor_turnover = (
        15
        if turnover_available
        and volume_ratio > 1
        and turnover > previous_turnover
        and volume_up
        else 0
    )
    bullish_candle = close is not None and open_ is not None and close > open_
    factor_candle = (
        (7 if bullish_candle else 0)
        + (8 if close is not None and ma5 is not None and close > ma5 else 0)
    )
    factors = [
        {"name": "BIAS超跌或回踩程度", "points": factor_bias, "max_points": 25, "available": bias6 is not None and bias12 is not None},
        {"name": "MA均线趋势", "points": factor_trend, "max_points": 25, "available": ma5 is not None and ma20 is not None},
        {"name": "成交量变化", "points": factor_volume, "max_points": 20, "available": prev_volume_ma5 is not None},
        {"name": "量比与换手率配合", "points": factor_turnover, "max_points": 15, "available": turnover_available},
        {"name": "K线止跌与价格确认", "points": factor_candle, "max_points": 15, "available": close is not None and open_ is not None and ma5 is not None},
    ]
    available_points = sum(item["max_points"] for item in factors if item["available"])
    earned_points = sum(item["points"] for item in factors if item["available"])
    normalized_score = earned_points / available_points * 100 if available_points else 0.0
    grade = (
        "强买入观察（仍需核验风险条件）"
        if normalized_score >= 80
        else "等待买入确认"
        if normalized_score >= 65
        else "继续观察"
        if normalized_score >= 50
        else "暂不参与"
    )
    return {
        "total_score": round(normalized_score, 1),
        "grade": grade,
        "available_weight_pct": round(available_points, 1),
        "factors": factors,
        "hard_risk_filters": [
            {
                "name": "MA20未向下且收盘未跌破MA20",
                "passed": not (
                    close is not None and ma20 is not None and ma20_slope is not None
                    and close < ma20 and ma20_slope < 0
                ),
                "detail": f"收盘 {_fmt(close)} / MA20 {_fmt(ma20)} / 5日斜率 {_fmt(ma20_slope)}%",
            },
            {
                "name": "存在可计算的风险收益比",
                "passed": None,
                "detail": "需结合具体入场价、结构止损和目标位人工核验；未由总分代替。",
            },
        ],
        "signal_confirmation_count": sum(
            item["status"] == "confirmed" for item in signals.values()
        ),
    }


def _serialise_value(value: Any, digits: int = 3) -> float | None:
    number = _number(value)
    return None if number is None else round(number, digits)


def _build_exit_signals(data: pd.DataFrame) -> list[dict[str, Any]]:
    last = data.iloc[-1]
    previous = data.iloc[-2]
    bias6 = _number(last.get("bias6"))
    previous_bias6 = _number(previous.get("bias6"))
    close = _number(last.get("close"))
    ma5 = _number(last.get("ma5"))
    ma20 = _number(last.get("ma20"))
    previous_close = _number(previous.get("close"))
    previous_ma20 = _number(previous.get("ma20"))
    bias6_down = (
        bias6 is not None
        and previous_bias6 is not None
        and bias6 < previous_bias6
    )
    bias6_zero_cross = (
        bias6 is not None
        and previous_bias6 is not None
        and previous_bias6 < 0
        and bias6 >= 0
    )
    close_below_ma20 = close is not None and ma20 is not None and close < ma20
    ma20_break_confirmed = (
        close_below_ma20
        and previous_close is not None
        and previous_ma20 is not None
        and previous_close < previous_ma20
    )

    take_profit = bias6 is not None and bias6 >= 5
    reduce_on_weakness = (
        bias6_down
        and close is not None
        and ma5 is not None
        and close < ma5
    )
    return [
        {
            "key": "BIAS_ZERO_RETURN",
            "name": "BIAS6回升至零轴附近",
            "triggered": bias6_zero_cross,
            "action": "watch",
            "action_label": "观察（可考虑分批止盈）",
            "detail": f"当前 BIAS6 {_fmt(bias6)}%；零轴回归不是机械卖出条件。",
        },
        {
            "key": "BIAS_OVERHEAT",
            "name": "BIAS6达到短线过热区",
            "triggered": take_profit,
            "action": "sell" if take_profit else "watch",
            "action_label": "卖出观察（关注分批止盈）" if take_profit else "观察",
            "detail": f"当前 BIAS6 {_fmt(bias6)}%；+5%为初始观察阈值，不是固定卖出标准。",
        },
        {
            "key": "BIAS_MA5_WEAKNESS",
            "name": "BIAS6向下拐头且收盘跌破MA5",
            "triggered": reduce_on_weakness,
            "action": "reduce" if reduce_on_weakness else "watch",
            "action_label": "减仓观察" if reduce_on_weakness else "观察",
            "detail": (
                f"BIAS6前值 {_fmt(previous_bias6)}% → 当前 {_fmt(bias6)}%；"
                f"收盘 {_fmt(close)} 元 / MA5 {_fmt(ma5)} 元。"
            ),
        },
        {
            "key": "BIAS_MA20_BREAK",
            "name": "有效跌破MA20",
            "triggered": close_below_ma20,
            "action": "sell" if ma20_break_confirmed else "watch",
            "action_label": (
                "卖出观察（连续两日收盘低于MA20，按计划退出）"
                if ma20_break_confirmed
                else "观察（单日跌破，等待确认）"
                if close_below_ma20
                else "观察"
            ),
            "detail": (
                f"收盘 {_fmt(close)} 元 / MA20 {_fmt(ma20)} 元；"
                f"前一日收盘 {_fmt(previous_close)} 元 / MA20 {_fmt(previous_ma20)} 元。"
            ),
        },
    ]


def analyze_bias(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    bias_period: int = 6,
) -> dict[str, Any]:
    if bias_period not in BIAS_PERIODS:
        raise ValueError(f"bias_period 必须为 {BIAS_PERIODS}")
    data = add_bias_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"BIAS策略至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")

    last_index = len(data) - 1
    pivots = _confirmed_swing_lows(data, bias_period)
    signals = _evaluate_signals(data, last_index, bias_period, pivots)
    for key, signal in signals.items():
        if signal["status"] == "confirmed":
            signal["action"] = "buy"
            signal["action_label"] = (
                "买入观察（风险收益比及硬性风控待核验）"
                if key != "BIAS_DIVERGENCE"
                else "买入观察（背离突破已确认，仍需核验MA20与风险收益比）"
            )
        else:
            signal["action"] = "watch"
            signal["action_label"] = (
                "观察（超跌不等于抄底）"
                if key == "BIAS_OVERSOLD" and signal["status"] == "watch"
                else "观察"
            )
    exit_signals = _build_exit_signals(data)
    score = _score_factors(data, last_index, signals)
    last = data.iloc[last_index]
    current_period = _number(last.get(f"bias{bias_period}"))
    confirmed = [key for key, value in signals.items() if value["status"] == "confirmed"]
    watching = [key for key, value in signals.items() if value["status"] == "watch"]
    overall_status = "confirmed" if confirmed else "watch" if watching else "inactive"
    if any(item["action"] == "sell" for item in exit_signals):
        action, action_label = "sell", "卖出观察"
    elif any(item["action"] == "reduce" for item in exit_signals):
        action, action_label = "reduce", "减仓观察"
    elif confirmed:
        action, action_label = "buy", "买入观察（须先核验风险收益比）"
    else:
        action, action_label = "watch", "观察"
    chart = []
    for _, row in data.tail(CHART_BARS).iterrows():
        chart.append({
            "trade_date": pd.Timestamp(row["trade_date"]).date().isoformat(),
            "close": _serialise_value(row["close"]),
            "ma5": _serialise_value(row.get("ma5")),
            "ma20": _serialise_value(row.get("ma20")),
            "bias6": _serialise_value(row.get("bias6")),
            "bias12": _serialise_value(row.get("bias12")),
            "bias24": _serialise_value(row.get("bias24")),
        })
    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "as_of_date": pd.Timestamp(last["trade_date"]).date().isoformat(),
        "bar_count": int(len(data)),
        "selected_bias_period": bias_period,
        "indicators": {
            "close": _serialise_value(last.get("close")),
            "ma5": _serialise_value(last.get("ma5")),
            "ma20": _serialise_value(last.get("ma20")),
            "ma20_slope_pct": _serialise_value(last.get("ma20_slope_pct")),
            "bias6": _serialise_value(last.get("bias6")),
            "bias12": _serialise_value(last.get("bias12")),
            "bias24": _serialise_value(last.get("bias24")),
            "selected_bias": _serialise_value(current_period),
            "volume": _serialise_value(last.get("volume")),
            "volume_ratio": _serialise_value(last.get("volume_ratio")),
            "turnover_rate": _serialise_value(last.get("turnover_rate")),
        },
        "signals": signals,
        "exit_signals": exit_signals,
        "summary": {
            "status": overall_status,
            "action": action,
            "action_label": action_label,
            "confirmed_signals": confirmed,
            "watch_signals": watching,
            "title": {
                "confirmed": "存在已确认的策略条件",
                "watch": "存在待确认观察信号",
                "inactive": "当前未触发策略信号",
            }[overall_status],
            "detail": "BIAS衡量价格偏离度，不是独立预测工具；总分不能覆盖硬性风控与风险收益比检查。",
        },
        "score": score,
        "chart": chart,
        "assumptions": {
            "oversold_bias6_threshold": -5,
            "oversold_bias12_threshold": -7,
            "pullback_bias6_range": [-3, 2],
            "divergence_confirmation_bars": PIVOT_RIGHT,
            "ma20_break_confirmation_closes": 2,
            "note": (
                "回踩BIAS区间 -3% 至 +2%、BIAS6 +5%过热阈值、连续2日收盘低于MA20的有效跌破规则"
                "均是实现中的初始观察参数，不是固定买卖标准。买入观察仍须核验风险收益比。"
            ),
        },
    }


def _exit_reason(
    row: pd.Series,
    *,
    entry_price: float,
    stop_loss_pct: float,
    bias_period: int,
    exit_rule: ExitRule,
    exit_bias_threshold: float,
) -> str | None:
    close = _number(row.get("close"))
    ma20 = _number(row.get("ma20"))
    bias = _number(row.get(f"bias{bias_period}"))
    if close is not None and close <= entry_price * (1 - stop_loss_pct):
        return "收盘触发固定比例止损"
    if exit_rule == "ma20_break" and close is not None and ma20 is not None and close < ma20:
        return "收盘跌破MA20"
    if (
        exit_rule == "bias_target"
        and bias is not None
        and bias >= exit_bias_threshold
    ):
        return f"BIAS{bias_period}达到{exit_bias_threshold:g}%离场阈值"
    return None


def backtest_bias(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    signal_type: str = "BIAS_PULLBACK",
    bias_period: int = 6,
    initial_capital: float = 100_000,
    stop_loss_pct: float = 0.08,
    exit_rule: ExitRule = "bias_target",
    exit_bias_threshold: float = 5,
    cost_rate: float = 0.001,
) -> dict[str, Any]:
    if signal_type not in BIAS_SIGNAL_KEYS:
        raise ValueError(f"signal_type 必须为 {BIAS_SIGNAL_KEYS}")
    if bias_period not in BIAS_PERIODS:
        raise ValueError(f"bias_period 必须为 {BIAS_PERIODS}")
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital 必须是有限正数")
    if not math.isfinite(stop_loss_pct) or not 0 < stop_loss_pct <= 0.2:
        raise ValueError("stop_loss_pct 必须大于0且不超过0.2")
    if exit_rule not in ("bias_target", "ma20_break"):
        raise ValueError("exit_rule 必须为 bias_target 或 ma20_break")
    if not math.isfinite(exit_bias_threshold) or not 0 <= exit_bias_threshold <= 20:
        raise ValueError("exit_bias_threshold 必须在0至20之间")
    if not math.isfinite(cost_rate) or not 0 <= cost_rate <= 0.1:
        raise ValueError("cost_rate 必须在0至0.1之间")

    data = add_bias_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"BIAS回测至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")
    pivots = _confirmed_swing_lows(data, bias_period)
    pivots_by_confirmation: dict[int, list[dict[str, Any]]] = {}
    for pivot in pivots:
        pivots_by_confirmation.setdefault(pivot["confirmation_index"], []).append(pivot)

    daily_signals: list[dict[str, dict[str, Any]]] = []
    active_pivots: list[dict[str, Any]] = []
    previous_confirmed = False
    entries = [False] * len(data)
    signal_log: list[dict[str, Any]] = []
    for index in range(len(data)):
        active_pivots.extend(pivots_by_confirmation.get(index, []))
        states = _evaluate_signals(data, index, bias_period, active_pivots)
        daily_signals.append(states)
        current_confirmed = states[signal_type]["status"] == "confirmed"
        entries[index] = current_confirmed and not previous_confirmed
        if entries[index]:
            signal_log.append({
                "trade_date": pd.Timestamp(data.iloc[index]["trade_date"]).date().isoformat(),
                "action": "signal",
                "price": _serialise_value(data.iloc[index]["close"]),
                "detail": f"{signal_type} 收盘确认；计划于下一交易日开盘评估成交。",
            })
        previous_confirmed = current_confirmed

    cash = float(initial_capital)
    position: dict[str, Any] | None = None
    pending_exit: str | None = None
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    for index, row in data.iterrows():
        trade_date = pd.Timestamp(row["trade_date"])
        sold_today = False
        if position is not None and pending_exit is not None:
            open_price = _number(row.get("open"))
            if open_price is not None:
                proceeds = position["quantity"] * open_price * (1 - cost_rate)
                cash += proceeds
                pnl = proceeds - position["entry_cost"]
                trades.append({
                    "entry_date": position["entry_date"],
                    "exit_date": trade_date.date().isoformat(),
                    "entry_price": round(position["entry_price"], 3),
                    "exit_price": round(open_price, 3),
                    "quantity": position["quantity"],
                    "pnl": round(pnl, 2),
                    "return_pct": round(pnl / position["entry_cost"] * 100, 2),
                    "exit_reason": pending_exit,
                })
                signal_log.append({
                    "trade_date": trade_date.date().isoformat(),
                    "action": "sell",
                    "price": round(open_price, 3),
                    "detail": f"{pending_exit}，次日开盘退出。",
                })
                position = None
                pending_exit = None
                sold_today = True

        if (
            position is None
            and not sold_today
            and index > 0
            and entries[index - 1]
        ):
            open_price = _number(row.get("open"))
            if open_price is not None and open_price > 0:
                quantity = int(
                    cash / (open_price * (1 + cost_rate)) // LOT_SIZE
                ) * LOT_SIZE
                if quantity > 0:
                    entry_cost = quantity * open_price * (1 + cost_rate)
                    cash -= entry_cost
                    position = {
                        "entry_date": trade_date.date().isoformat(),
                        "entry_price": open_price,
                        "entry_cost": entry_cost,
                        "quantity": quantity,
                        "entry_index": index,
                    }
                    signal_log.append({
                        "trade_date": trade_date.date().isoformat(),
                        "action": "buy",
                        "price": round(open_price, 3),
                        "detail": f"前一交易日 {signal_type} 收盘确认，次日开盘买入。",
                    })

        if position is not None and index > position["entry_index"] and pending_exit is None:
            pending_exit = _exit_reason(
                row,
                entry_price=position["entry_price"],
                stop_loss_pct=stop_loss_pct,
                bias_period=bias_period,
                exit_rule=exit_rule,
                exit_bias_threshold=exit_bias_threshold,
            )

        close = _number(row.get("close")) or 0.0
        equity = cash
        if position is not None:
            equity += position["quantity"] * close * (1 - cost_rate)
        equity_curve.append({
            "trade_date": trade_date.date().isoformat(),
            "equity": round(equity, 2),
        })

    ending_equity = equity_curve[-1]["equity"]
    open_position = None
    if position is not None:
        last_close = _number(data.iloc[-1].get("close"))
        unrealised_pnl = (
            position["quantity"] * (last_close * (1 - cost_rate) - position["entry_price"] * (1 + cost_rate))
            if last_close is not None else 0.0
        )
        open_position = {
            "entry_date": position["entry_date"],
            "avg_price": round(position["entry_price"], 3),
            "quantity": position["quantity"],
            "last_price": _serialise_value(last_close),
            "unrealised_pnl": round(unrealised_pnl, 2),
        }
    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "signal_type": signal_type,
        "bias_period": bias_period,
        "exit_rule": exit_rule,
        "exit_bias_threshold": exit_bias_threshold if exit_rule == "bias_target" else None,
        "initial_capital": round(initial_capital, 2),
        "ending_equity": round(ending_equity, 2),
        "total_return_pct": round((ending_equity / initial_capital - 1) * 100, 2),
        "annualized_return_pct": _annualised(initial_capital, ending_equity, equity_curve),
        "max_drawdown_pct": _max_drawdown(equity_curve),
        "win_rate_pct": _win_rate(trades),
        "profit_factor": _profit_factor(trades),
        "trade_count": len(trades),
        "stop_loss_pct": stop_loss_pct,
        "cost_rate_per_side": cost_rate,
        "open_position": open_position,
        "trades": trades,
        "signal_log": signal_log,
        "equity_curve": equity_curve,
        "execution": (
            "仅使用日线收盘信号，次日开盘成交；单标的全仓、100股整数手；"
            "固定比例止损与所选离场条件在收盘触发，下一交易日开盘退出。"
            "单边成本按 cost_rate 估算，未模拟停牌、涨跌停无法成交、逐笔滑点和税费差异；"
            "期末未平仓按收盘价并扣估计卖出成本计入权益，不强制清算。"
        ),
        "assumptions": {
            "entry": "所选信号首次从未确认转为确认后，下一交易日开盘买入。",
            "stop_loss": "收盘价相对入场价跌幅达到 stop_loss_pct 后，下一交易日开盘退出。",
            "exit_rule": (
                f"BIAS{bias_period} 达到 {exit_bias_threshold:g}% 后次日开盘退出。"
                if exit_rule == "bias_target"
                else "收盘跌破 MA20 后次日开盘退出。"
            ),
            "costs": "买入与卖出各按 cost_rate 收取单边成本；未模拟不同佣金与印花税。",
            "limitations": "仅日线单标的研究回测，未按牛熊震荡分组，也未加入涨跌停、停牌、滑点和独立样本外区间。",
        },
    }
