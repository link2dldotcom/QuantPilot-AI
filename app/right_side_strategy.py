"""右侧突破后缩量回踩（第二买点）波段策略。

策略分三段推进，只使用当日及之前已完成的日线，信号在收盘生成、次日开盘成交，
从而天然满足 A 股 T+1 规则：

1. 阶段一（T0 右侧突破，只观察）：收盘上穿 MA20（或近 3 日内刚完成有效突破），
   当日收阳，成交量 >= vol_expand_ratio * VOL_MA5，且 MACD 金叉红柱。
2. 阶段二（T0 后 1~5 个交易日缩量回踩）：最低价或收盘价回踩至
   ``[MA20*0.99, MA20*1.015]``，收盘不破 ``MA20*0.985``，成交量 <= vol_shrink_ratio * T0 成交量。
3. 阶段三（分批建仓）：回踩日收出止跌K线（阳线或长下影）后，次日开盘买入计划仓位的 60%；
   首笔后 1~3 个交易日内若收盘站稳 MA5 且成交量较前一日放大，补齐剩余 40%。

卖出与风控：
* 硬止损：收盘 <= 平均成本 * (1 - stop_loss_pct)，次日开盘清仓；
* 保本保护：持仓最高价曾达到平均成本 * 1.10 后，止损线上移至平均成本 * 1.005；
* 趋势止盈：收盘连续 2 个交易日跌破 MA20，或单日放量长阴跌破 MA20*0.98，次日开盘清仓。
* 60~75 个交易日只是持仓参考上限，不强制到期卖出，以趋势破位为准。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.long_term_strategy import (
    LOT_SIZE,
    _annualised,
    _close_trade,
    _max_drawdown,
    _profit_factor,
    _win_rate,
    add_long_term_indicators,
)
from app.backtest_engine import (
    buy_fill,
    can_execute,
    prepare_execution_bars,
    sell_fill,
)

STRATEGY_NAME = "right_side_pullback"
MIN_DAILY_BARS = 80
CHART_BARS = 150
BOLL_PERIOD = 20
BOLL_STD_MULT = 2.0
PULLBACK_WINDOW = 5
ADD_ON_WINDOW = 3
BREAKEVEN_TRIGGER = 0.10
BREAKEVEN_STOP = 0.005
MAX_HOLD_REFERENCE = 75
STOP_LOSS_MIN = 0.05
STOP_LOSS_MAX = 0.08

STATE_LABELS = {
    "awaiting_breakout": "等待右侧突破",
    "awaiting_pullback": "突破确认，等待缩量回踩",
    "pullback_waiting_candle": "回踩到位，等待止跌K线",
    "first_entry_ready": "回踩+止跌K线，可建首笔 60%",
    "awaiting_add": "已建首笔，等待站稳 MA5 加仓",
    "add_ready": "可补仓 40%",
    "add_done": "已完成 60% + 40% 建仓",
    "add_expired": "加仓窗口已过，持有 60% 首笔",
    "expired": "回踩窗口已失效",
}


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def add_right_side_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """在通用指标上补充 BOLL(20,2)、MACD 柱与K线实体/影线。"""
    data = add_long_term_indicators(bars)
    close = data["close"]

    mid = close.rolling(BOLL_PERIOD, min_periods=BOLL_PERIOD).mean()
    std = close.rolling(BOLL_PERIOD, min_periods=BOLL_PERIOD).std(ddof=0)
    data["boll_mid"] = mid
    data["boll_up"] = mid + BOLL_STD_MULT * std
    data["boll_dn"] = mid - BOLL_STD_MULT * std
    data["macd_bar"] = 2 * (data["macd_dif"] - data["macd_dea"])

    candle_range = (data["high"] - data["low"]).replace(0, np.nan)
    body_top = pd.concat([data["open"], close], axis=1).max(axis=1)
    body_bottom = pd.concat([data["open"], close], axis=1).min(axis=1)
    data["upper_shadow"] = data["high"] - body_top
    data["lower_shadow"] = body_bottom - data["low"]
    data["body"] = (close - data["open"]).abs()
    data["body_ratio"] = (data["body"] / candle_range).clip(upper=1.0)
    data["lower_shadow_ratio"] = (data["lower_shadow"] / candle_range).clip(upper=1.0).fillna(0.0)
    data["is_bull"] = close > data["open"]
    data["prev_close"] = close.shift(1)
    data["prev_volume"] = data["volume"].shift(1)

    prev_ma20 = data["ma20"].shift(1)
    data["cross_up"] = (close > data["ma20"]) & (data["prev_close"] <= prev_ma20)
    data["recent_breakout"] = (
        data["cross_up"].astype(int).rolling(3, min_periods=1).max().fillna(0) > 0
    )
    return data


# ---------------------------------------------------------------------------
# 规则判定
# ---------------------------------------------------------------------------
def _is_breakout(row: pd.Series, vol_expand_ratio: float) -> bool:
    """阶段一：T0 右侧放量突破（只观察，不买入）。"""
    ma20 = _number(row.get("ma20"))
    volume_ma5 = _number(row.get("volume_ma5"))
    dif = _number(row.get("macd_dif"))
    dea = _number(row.get("macd_dea"))
    bar = _number(row.get("macd_bar"))
    close = _number(row.get("close"))
    open_ = _number(row.get("open"))
    volume = _number(row.get("volume"))
    if None in (ma20, volume_ma5, dif, dea, bar, close, open_, volume):
        return False
    if volume_ma5 <= 0:
        return False
    crossed = bool(row.get("cross_up")) or bool(row.get("recent_breakout"))
    bullish = close > open_
    volume_ok = volume >= vol_expand_ratio * volume_ma5
    macd_ok = dif > dea and bar > 0
    return bool(crossed and bullish and volume_ok and macd_ok)


def _pullback_state(row: pd.Series, t0_volume: float, vol_shrink_ratio: float) -> dict[str, Any]:
    """阶段二：缩量回踩支撑区间。"""
    ma20 = _number(row.get("ma20"))
    low = _number(row.get("low"))
    close = _number(row.get("close"))
    volume = _number(row.get("volume"))
    if None in (ma20, low, close, volume) or ma20 <= 0:
        return {
            "passed": False,
            "touched": False,
            "hold_ma20": False,
            "volume_shrunk": False,
            "ma20": None,
            "zone_low": None,
            "zone_high": None,
            "volume_ratio_to_t0": None,
        }
    zone_low = ma20 * 0.99
    zone_high = ma20 * 1.015
    low_in_zone = zone_low <= low <= zone_high
    close_in_zone = zone_low <= close <= zone_high
    # 允许盘中下影线刺破 MA20，但收盘需守在 MA20*0.985 之上。
    hold_ma20 = close >= ma20 * 0.985
    volume_shrunk = t0_volume > 0 and volume <= vol_shrink_ratio * t0_volume
    touched = low_in_zone or close_in_zone
    return {
        "passed": bool(touched and hold_ma20 and volume_shrunk),
        "touched": bool(touched),
        "hold_ma20": bool(hold_ma20),
        "volume_shrunk": bool(volume_shrunk),
        "ma20": ma20,
        "zone_low": zone_low,
        "zone_high": zone_high,
        "low_in_zone": bool(low_in_zone),
        "close_in_zone": bool(close_in_zone),
        "volume_ratio_to_t0": volume / t0_volume if t0_volume > 0 else None,
    }


def _stop_fall_candle(row: pd.Series) -> tuple[bool, str]:
    """止跌K线：阳线或长下影线（下影占振幅 50% 以上）。"""
    close = _number(row.get("close"))
    open_ = _number(row.get("open"))
    high = _number(row.get("high"))
    low = _number(row.get("low"))
    if None in (close, open_, high, low) or high <= low:
        return False, ""
    if close > open_:
        return True, "阳线"
    if (min(open_, close) - low) >= 0.5 * (high - low):
        return True, "长下影线"
    return False, ""


def _is_long_bearish_break(row: pd.Series, vol_expand_ratio: float) -> bool:
    """单日放量长阴跌破 MA20*0.98。"""
    close = _number(row.get("close"))
    open_ = _number(row.get("open"))
    ma20 = _number(row.get("ma20"))
    volume = _number(row.get("volume"))
    volume_ma5 = _number(row.get("volume_ma5"))
    body_ratio = _number(row.get("body_ratio")) or 0.0
    if None in (close, open_, ma20, volume, volume_ma5) or ma20 <= 0:
        return False
    return bool(
        close < ma20 * 0.98
        and close < open_
        and body_ratio >= 0.5
        and volume_ma5 > 0
        and volume >= vol_expand_ratio * volume_ma5
    )


# ---------------------------------------------------------------------------
# 分析与结构化输出
# ---------------------------------------------------------------------------
def analyze_right_side(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    stop_loss_pct: float = 0.065,
    vol_expand_ratio: float = 1.5,
    vol_shrink_ratio: float = 0.6,
    position_pct: float = 0.30,
    cost_rate: float = 0.001,
) -> dict[str, Any]:
    _validate(initial_capital, stop_loss_pct, vol_expand_ratio, vol_shrink_ratio, position_pct, cost_rate)
    data = add_right_side_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"右侧交易策略至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")

    last_index = len(data) - 1
    last = data.iloc[last_index]
    t0_index = _latest_breakout_index(data, vol_expand_ratio)

    state: dict[str, Any] = {
        "stage": "awaiting_breakout",
        "stage_label": STATE_LABELS["awaiting_breakout"],
        "breakout": None,
        "pullback": None,
        "days_since_breakout": None,
        "note": "最近 15 个交易日内没有出现符合条件（放量上穿 MA20 + 阳线 + MACD 红柱）的右侧突破。",
    }
    pullback: dict[str, Any] | None = None
    trigger_index: int | None = None
    add_index: int | None = None
    t0: pd.Series | None = None
    t0_volume = 0.0

    if t0_index is not None:
        t0 = data.iloc[t0_index]
        t0_volume = float(t0["volume"])
        days_since = last_index - t0_index
        state["breakout"] = _serialise_breakout(t0, vol_expand_ratio)
        state["days_since_breakout"] = int(days_since)

        for offset in range(1, PULLBACK_WINDOW + 1):
            index = t0_index + offset
            if index > last_index:
                break
            row = data.iloc[index]
            info = _pullback_state(row, t0_volume, vol_shrink_ratio)
            if not info["passed"]:
                continue
            if pullback is None:
                pullback = _serialise_pullback(row, info, t0_volume)
                pullback["day_offset"] = offset
            stop_fall, candle_label = _stop_fall_candle(row)
            if stop_fall:
                trigger_index = index
                pullback["stop_fall"] = candle_label
                break

        if pullback is not None:
            state["pullback"] = pullback

        if trigger_index is not None:
            trigger_row = data.iloc[trigger_index]
            if trigger_index == last_index:
                state["stage"] = "first_entry_ready"
                state["stage_label"] = STATE_LABELS["first_entry_ready"]
                state["note"] = (
                    f"{pd.Timestamp(trigger_row['trade_date']).date().isoformat()} 回踩到位并收出"
                    f"{pullback['stop_fall']}，可在次日开盘买入计划仓位的 60%。"
                )
            else:
                add_index = _find_add_on_index(data, trigger_index, last_index)
                if add_index == last_index:
                    state["stage"] = "add_ready"
                    state["stage_label"] = STATE_LABELS["add_ready"]
                    state["note"] = "首笔已具备，今日收盘站稳 MA5 且成交量放大，可补足剩余 40% 仓位。"
                elif add_index is not None:
                    state["stage"] = "add_done"
                    state["stage_label"] = STATE_LABELS["add_done"]
                    state["note"] = "60% 首笔与 40% 加仓条件均已触发，按趋势与止损规则持有。"
                elif last_index - trigger_index > ADD_ON_WINDOW:
                    state["stage"] = "add_expired"
                    state["stage_label"] = STATE_LABELS["add_expired"]
                    state["note"] = "加仓窗口（首笔后 3 个交易日）已过，维持 60% 首笔仓位。"
                else:
                    state["stage"] = "awaiting_add"
                    state["stage_label"] = STATE_LABELS["awaiting_add"]
                    state["note"] = "首笔已触发，等待收盘站稳 MA5 且成交量较前一日放大后补 40%。"
        elif pullback is not None and days_since <= PULLBACK_WINDOW:
            state["stage"] = "pullback_waiting_candle"
            state["stage_label"] = STATE_LABELS["pullback_waiting_candle"]
            state["note"] = "回踩与缩量条件已满足，但当日未收出止跌K线，继续等待。"
        elif days_since <= PULLBACK_WINDOW:
            state["stage"] = "awaiting_pullback"
            state["stage_label"] = STATE_LABELS["awaiting_pullback"]
            state["note"] = (
                f"突破已确认，当前为突破后第 {days_since} 个交易日，等待缩量回踩 "
                f"[MA20*0.99, MA20*1.015] 并收出止跌K线。"
            )
        else:
            state["stage"] = "expired"
            state["stage_label"] = STATE_LABELS["expired"]
            state["note"] = f"突破后 {PULLBACK_WINDOW} 个交易日内未出现合规缩量回踩，本次信号失效。"

    reference_price = _number(last.get("close")) or 0.0
    plan = _build_plan(
        reference_price,
        initial_capital,
        position_pct,
        stop_loss_pct,
        cost_rate,
    )

    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "as_of_date": pd.Timestamp(last["trade_date"]).date().isoformat(),
        "bar_count": int(len(data)),
        "indicators": _serialise_indicators(last),
        "state": state,
        "checks": _build_checks(data, last_index, t0, pullback, trigger_index, add_index, vol_expand_ratio, vol_shrink_ratio),
        "signal": _build_signal(state),
        "plan": plan,
        "chart": _serialise_chart(
            data,
            breakout_date=state["breakout"]["trade_date"] if state["breakout"] else None,
            pullback_date=pullback["trade_date"] if pullback else None,
            trigger_date=(
                pd.Timestamp(data.iloc[trigger_index]["trade_date"]).date().isoformat()
                if trigger_index is not None
                else None
            ),
        ),
    }


def _latest_breakout_index(data: pd.DataFrame, vol_expand_ratio: float) -> int | None:
    """在最近 15 个交易日内向前寻找最新的 T0 突破日。"""
    start = max(0, len(data) - 15)
    for index in range(len(data) - 1, start - 1, -1):
        if _is_breakout(data.iloc[index], vol_expand_ratio):
            return index
    return None


def _find_add_on_index(data: pd.DataFrame, trigger_index: int, last_index: int) -> int | None:
    """首笔后 1~3 个交易日内，收盘站稳 MA5 且成交量较前一日放大。"""
    for index in range(trigger_index + 1, min(trigger_index + ADD_ON_WINDOW, last_index) + 1):
        row = data.iloc[index]
        close = _number(row.get("close"))
        ma5 = _number(row.get("ma5"))
        volume = _number(row.get("volume"))
        prev_volume = _number(row.get("prev_volume"))
        if None in (close, ma5, volume, prev_volume):
            continue
        if close > ma5 and volume > prev_volume:
            return index
    return None


def _build_plan(
    reference_price: float,
    initial_capital: float,
    position_pct: float,
    stop_loss_pct: float,
    cost_rate: float,
) -> dict[str, Any]:
    budget = initial_capital * position_pct
    first_amount = budget * 0.6
    add_amount = budget * 0.4
    first_quantity = _affordable_quantity(first_amount, reference_price, cost_rate)
    add_quantity = _affordable_quantity(add_amount, reference_price, cost_rate)
    projected_cost = reference_price * (1 + cost_rate)
    return {
        "position_pct": position_pct,
        "planned_amount": round(budget, 2),
        "first_tranche_pct": 0.6,
        "add_tranche_pct": 0.4,
        "first_quantity": first_quantity,
        "first_amount": round(first_quantity * projected_cost, 2),
        "add_quantity": add_quantity,
        "add_amount": round(add_quantity * projected_cost, 2),
        "reference_price": round(reference_price, 3),
        "stop_loss_pct": stop_loss_pct,
        "stop_price": _round(reference_price * (1 - stop_loss_pct)),
        "breakeven_trigger_price": _round(reference_price * (1 + BREAKEVEN_TRIGGER)),
        "breakeven_stop_price": _round(reference_price * (1 + BREAKEVEN_STOP)),
        "max_hold_reference_days": MAX_HOLD_REFERENCE,
        "execution": "收盘确认信号，次日开盘按 100 股整数倍成交；T+1，买入当日不可卖出",
    }


def _affordable_quantity(amount: float, price: float, cost_rate: float) -> int:
    if price <= 0 or amount <= 0:
        return 0
    return int(amount // (price * (1 + cost_rate)) // LOT_SIZE) * LOT_SIZE


def _build_checks(
    data: pd.DataFrame,
    last_index: int,
    t0: pd.Series | None,
    pullback: dict[str, Any] | None,
    trigger_index: int | None,
    add_index: int | None,
    vol_expand_ratio: float,
    vol_shrink_ratio: float,
) -> list[dict[str, Any]]:
    last = data.iloc[last_index]
    stage1_row = t0 if t0 is not None else last
    ma20 = _number(stage1_row.get("ma20"))
    close = _number(stage1_row.get("close"))
    open_ = _number(stage1_row.get("open"))
    volume = _number(stage1_row.get("volume"))
    volume_ma5 = _number(stage1_row.get("volume_ma5"))
    dif = _number(stage1_row.get("macd_dif"))
    dea = _number(stage1_row.get("macd_dea"))
    bar = _number(stage1_row.get("macd_bar"))

    stage1 = [
        {
            "label": "收盘上穿 MA20（近 3 日内有效突破）",
            "passed": bool(stage1_row.get("cross_up")) or bool(stage1_row.get("recent_breakout")),
            "detail": f"收盘 {_round(close)} / MA20 {_round(ma20)}",
        },
        {
            "label": "突破日收阳线",
            "passed": close is not None and open_ is not None and close > open_,
            "detail": f"开盘 {_round(open_)} / 收盘 {_round(close)}",
        },
        {
            "label": f"成交量 ≥ {vol_expand_ratio:g} 倍 VOL_MA5",
            "passed": volume is not None and volume_ma5 is not None and volume_ma5 > 0 and volume >= vol_expand_ratio * volume_ma5,
            "detail": f"成交量 {_format_volume(volume)} / VOL_MA5 {_format_volume(volume_ma5)}",
        },
        {
            "label": "MACD 金叉且红柱",
            "passed": dif is not None and dea is not None and bar is not None and dif > dea and bar > 0,
            "detail": f"DIF {_round(dif, 4)} / DEA {_round(dea, 4)} / 柱 {_round(bar, 4)}",
        },
    ]

    if pullback is not None:
        pb_row = data[data["trade_date"] == pd.Timestamp(pullback["trade_date"])]
        pb_series = pb_row.iloc[0] if not pb_row.empty else last
    else:
        pb_series = last
    pb_state = _pullback_state(pb_series, float(t0["volume"]) if t0 is not None else 0.0, vol_shrink_ratio)
    stage2 = [
        {
            "label": "回踩至 [MA20*0.99, MA20*1.015]",
            "passed": pb_state["touched"],
            "detail": f"最低 {_round(pb_series.get('low'))} / 区间 {_round(pb_state['zone_low'])} ~ {_round(pb_state['zone_high'])}",
        },
        {
            "label": "收盘未有效跌破 MA20（> MA20*0.985）",
            "passed": pb_state["hold_ma20"],
            "detail": f"收盘 {_round(pb_series.get('close'))} / MA20 {_round(pb_state['ma20'])}",
        },
        {
            "label": f"成交量 ≤ T0 成交量的 {vol_shrink_ratio:g} 倍",
            "passed": pb_state["volume_shrunk"],
            "detail": (
                f"回踩量 {_format_volume(_number(pb_series.get('volume')))}"
                f" / T0 量 {_format_volume(_number(t0['volume']) if t0 is not None else None)}"
            ),
        },
    ]

    trigger_row = data.iloc[trigger_index] if trigger_index is not None else last
    stop_fall, candle_label = _stop_fall_candle(trigger_row)
    add_row = data.iloc[add_index] if add_index is not None else last
    add_close = _number(add_row.get("close"))
    add_ma5 = _number(add_row.get("ma5"))
    add_volume = _number(add_row.get("volume"))
    add_prev_volume = _number(add_row.get("prev_volume"))
    stage3 = [
        {
            "label": "回踩日收出止跌K线（阳线 / 长下影）",
            "passed": stop_fall,
            "detail": f"{pd.Timestamp(trigger_row['trade_date']).date().isoformat()} · {candle_label or '未出现'}",
        },
        {
            "label": "首笔后 1~3 日收盘站稳 MA5",
            "passed": add_close is not None and add_ma5 is not None and add_close > add_ma5,
            "detail": f"收盘 {_round(add_close)} / MA5 {_round(add_ma5)}",
        },
        {
            "label": "加仓日成交量较前一日放大",
            "passed": add_volume is not None and add_prev_volume is not None and add_volume > add_prev_volume,
            "detail": f"成交量 {_format_volume(add_volume)} / 前日 {_format_volume(add_prev_volume)}",
        },
    ]

    return [
        {"stage": "阶段一 · 右侧突破确认", "tone": "breakout", "items": stage1},
        {"stage": "阶段二 · 缩量回踩窗口", "tone": "pullback", "items": stage2},
        {"stage": "阶段三 · 分批建仓", "tone": "entry", "items": stage3},
    ]


def _build_signal(state: dict[str, Any]) -> dict[str, Any]:
    stage = state["stage"]
    if stage == "first_entry_ready":
        return {
            "action": "buy_first",
            "title": "首笔 60% 建仓",
            "detail": "右侧突破后缩量回踩到位并收出止跌K线，次日开盘买入计划仓位的 60%。",
        }
    if stage == "add_ready":
        return {
            "action": "buy_add",
            "title": "补仓 40%",
            "detail": "收盘站稳 MA5 且成交量放大，可在次日开盘补齐剩余 40% 仓位。",
        }
    if stage in {"awaiting_breakout", "awaiting_pullback", "pullback_waiting_candle", "awaiting_add"}:
        return {
            "action": "wait",
            "title": "等待信号",
            "detail": state["note"],
        }
    if stage == "expired":
        return {
            "action": "wait",
            "title": "本次信号失效",
            "detail": state["note"],
        }
    return {
        "action": "hold",
        "title": "按计划持有",
        "detail": state["note"],
    }


def _serialise_indicators(row: pd.Series) -> dict[str, Any]:
    keys = (
        "close",
        "ma5",
        "ma10",
        "ma20",
        "boll_mid",
        "boll_up",
        "boll_dn",
        "macd_dif",
        "macd_dea",
        "macd_bar",
        "volume",
        "volume_ma5",
        "volume_ratio",
        "turnover_rate",
    )
    return {key: _round(row.get(key)) for key in keys}


def _serialise_breakout(row: pd.Series, vol_expand_ratio: float) -> dict[str, Any]:
    volume = _number(row.get("volume"))
    volume_ma5 = _number(row.get("volume_ma5"))
    return {
        "trade_date": pd.Timestamp(row["trade_date"]).date().isoformat(),
        "open": _round(row.get("open")),
        "close": _round(row.get("close")),
        "high": _round(row.get("high")),
        "ma20": _round(row.get("ma20")),
        "volume": _round(volume, 0),
        "volume_ma5": _round(volume_ma5, 0),
        "volume_expand_ratio": _round(volume / volume_ma5, 2) if volume and volume_ma5 else None,
        "volume_threshold": vol_expand_ratio,
        "macd_dif": _round(row.get("macd_dif"), 4),
        "macd_dea": _round(row.get("macd_dea"), 4),
        "macd_bar": _round(row.get("macd_bar"), 4),
    }


def _serialise_pullback(row: pd.Series, info: dict[str, Any], t0_volume: float) -> dict[str, Any]:
    return {
        "trade_date": pd.Timestamp(row["trade_date"]).date().isoformat(),
        "open": _round(row.get("open")),
        "low": _round(row.get("low")),
        "close": _round(row.get("close")),
        "ma20": _round(info["ma20"]),
        "zone_low": _round(info["zone_low"]),
        "zone_high": _round(info["zone_high"]),
        "volume": _round(row.get("volume"), 0),
        "t0_volume": _round(t0_volume, 0),
        "volume_ratio_to_t0": _round(info["volume_ratio_to_t0"], 2),
        "hold_ma20": info["hold_ma20"],
        "volume_shrunk": info["volume_shrunk"],
        "stop_fall": None,
    }


def _serialise_chart(
    data: pd.DataFrame,
    *,
    breakout_date: str | None,
    pullback_date: str | None,
    trigger_date: str | None,
) -> dict[str, Any]:
    window = data.tail(CHART_BARS)
    points = [
        {
            "trade_date": pd.Timestamp(row.trade_date).date().isoformat(),
            "close": round(float(row.close), 3),
            "ma5": _round(row.ma5),
            "ma20": _round(row.ma20),
            "boll_up": _round(row.boll_up),
            "boll_dn": _round(row.boll_dn),
            "volume": _round(row.volume, 0),
        }
        for row in window.itertuples()
    ]
    markers: list[dict[str, str]] = []
    for date, kind, label in (
        (breakout_date, "breakout", "突破"),
        (pullback_date, "pullback", "回踩"),
        (trigger_date, "trigger", "买点"),
    ):
        if date and any(point["trade_date"] == date for point in points):
            markers.append({"trade_date": date, "kind": kind, "label": label})
    return {"points": points, "markers": markers}


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------
def backtest_right_side(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    stop_loss_pct: float = 0.065,
    vol_expand_ratio: float = 1.5,
    vol_shrink_ratio: float = 0.6,
    position_pct: float = 0.30,
    cost_rate: float = 0.001,
) -> dict[str, Any]:
    """按状态机做日线回测：收盘出信号，次日开盘成交，遵守 T+1 与 100 股整数倍。"""
    _validate(initial_capital, stop_loss_pct, vol_expand_ratio, vol_shrink_ratio, position_pct, cost_rate)
    data = add_right_side_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"右侧交易回测至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")
    data = prepare_execution_bars(data)

    warmup = 30
    cash = float(initial_capital)
    position: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    watching: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    signal_log: list[dict[str, Any]] = []

    first_amount = initial_capital * position_pct * 0.6
    add_amount = initial_capital * position_pct * 0.4

    for index in range(len(data)):
        row = data.iloc[index]
        trade_date = pd.Timestamp(row["trade_date"])
        open_price = float(row["open"])
        high_price = float(row["high"])
        close_price = float(row["close"])

        # ---- 1. 执行前一日收盘生成的委托（次日开盘成交） --------------------
        if pending is not None and index >= warmup:
            if pending["side"] == "sell" and position is not None:
                if not can_execute(row, "sell"):
                    equity_curve.append({
                        "trade_date": trade_date.date().isoformat(),
                        "equity": round(cash + (position["quantity"] * close_price if position else 0.0), 2),
                    })
                    continue
                quantity = position["quantity"]
                _, proceeds = sell_fill(
                    quantity,
                    open_price,
                    sell_commission=cost_rate,
                )
                cash += proceeds
                exit_price = open_price * (1 - 0.001)
                trade = _close_trade(
                    {"date": position["entry_date"], "price": position["avg_price"]},
                    trade_date,
                    exit_price,
                    quantity,
                    pending["reason"],
                    0.0,
                )
                pnl = proceeds - position["invested"]
                trade["pnl"] = round(pnl, 2)
                trade["return_pct"] = round(pnl / position["invested"] * 100, 2)
                trade["tranches"] = position["tranches"]
                trades.append(trade)
                signal_log.append({
                    "trade_date": trade_date.date().isoformat(),
                    "action": "sell",
                    "price": _round(open_price),
                    "detail": pending["reason"],
                })
                position = None
            elif pending["side"] == "buy":
                if not can_execute(row, "buy"):
                    equity_curve.append({
                        "trade_date": trade_date.date().isoformat(),
                        "equity": round(cash + (position["quantity"] * close_price if position else 0.0), 2),
                    })
                    continue
                quantity, fill_price, cost = buy_fill(
                    cash,
                    open_price,
                    budget_ratio=pending["amount"] / initial_capital if pending["amount"] > 0 else 1.0,
                    buy_commission=cost_rate,
                )
                if quantity > 0:
                    cash -= cost
                    if position is None:
                        position = {
                            "quantity": quantity,
                            "avg_price": fill_price,
                            "invested": cost,
                            "entry_date": trade_date.date().isoformat(),
                            "first_index": index,
                            "added": False,
                            "add_deadline": index + ADD_ON_WINDOW,
                            "highest": high_price,
                            "breakeven": False,
                            "below_ma20_days": 0,
                            "tranches": 1,
                        }
                    else:
                        total_quantity = position["quantity"] + quantity
                        position["avg_price"] = (
                            position["avg_price"] * position["quantity"] + fill_price * quantity
                        ) / total_quantity
                        position["quantity"] = total_quantity
                        position["invested"] += cost
                        position["added"] = True
                        position["tranches"] += 1
                    signal_log.append({
                        "trade_date": trade_date.date().isoformat(),
                        "action": "buy",
                        "price": _round(fill_price),
                        "detail": "首笔 60%" if pending["kind"] == "first" else "补仓 40%",
                    })
            pending = None

        # ---- 2. 收盘风控与趋势管理 -----------------------------------------
        if position is not None:
            position["highest"] = max(position["highest"], high_price)
            base_stop = position["avg_price"] * (1 - stop_loss_pct)
            if not position["breakeven"] and position["highest"] >= position["avg_price"] * (1 + BREAKEVEN_TRIGGER):
                position["breakeven"] = True
            effective_stop = (
                max(base_stop, position["avg_price"] * (1 + BREAKEVEN_STOP))
                if position["breakeven"]
                else base_stop
            )
            ma20 = _number(row.get("ma20"))
            if close_price <= effective_stop:
                position["below_ma20_days"] = 0
                if pending is None:
                    pending = {
                        "side": "sell",
                        "reason": "保本止损" if position["breakeven"] else "硬止损",
                    }
            elif ma20 is not None:
                if close_price < ma20:
                    position["below_ma20_days"] += 1
                else:
                    position["below_ma20_days"] = 0
                if pending is None and position["below_ma20_days"] >= 2:
                    pending = {"side": "sell", "reason": "跌破MA20"}
                if pending is None and _is_long_bearish_break(row, vol_expand_ratio):
                    pending = {"side": "sell", "reason": "放量破位"}
                if pending is None and index - position["first_index"] >= MAX_HOLD_REFERENCE:
                    position["hold_reference"] = True

        # ---- 3. 空仓时识别右侧突破与缩量回踩 ------------------------------
        if position is None and pending is None and index >= warmup:
            if watching is None and _is_breakout(row, vol_expand_ratio):
                watching = {"t0_index": index, "t0_volume": float(row["volume"])}
                signal_log.append({
                    "trade_date": trade_date.date().isoformat(),
                    "action": "breakout",
                    "price": _round(close_price),
                    "detail": "右侧放量突破 MA20，进入回踩观察",
                })
            if watching is not None:
                offset = index - watching["t0_index"]
                if offset > PULLBACK_WINDOW:
                    watching = None
                elif offset > 0:
                    pullback_state = _pullback_state(
                        row, watching["t0_volume"], vol_shrink_ratio
                    )
                    stop_fall, candle_label = _stop_fall_candle(row)
                    if pullback_state["passed"] and stop_fall:
                        pending = {
                            "side": "buy",
                            "kind": "first",
                            "amount": first_amount,
                        }
                        watching = None
                        signal_log.append({
                            "trade_date": trade_date.date().isoformat(),
                            "action": "signal",
                            "price": _round(close_price),
                            "detail": f"缩量回踩 + {candle_label}，次日开盘买入 60%",
                        })
                    elif offset >= PULLBACK_WINDOW:
                        watching = None

        # ---- 4. 首笔后的加仓追踪 ------------------------------------------
        if position is not None and pending is None and not position["added"]:
            if index > position["first_index"] and index <= position["add_deadline"]:
                ma5 = _number(row.get("ma5"))
                prev_volume = _number(row.get("prev_volume"))
                volume = _number(row.get("volume"))
                if (
                    ma5 is not None
                    and prev_volume is not None
                    and volume is not None
                    and close_price > ma5
                    and volume > prev_volume
                ):
                    pending = {"side": "buy", "kind": "add", "amount": add_amount}
            elif index > position["add_deadline"]:
                position["added"] = True

        equity_curve.append({
            "trade_date": trade_date.date().isoformat(),
            "equity": round(cash + (position["quantity"] * close_price if position else 0.0), 2),
        })

    # 回测结束仍持仓时按最后一个收盘价标记，不强制平仓（以趋势破位为退出依据）。
    final_equity = equity_curve[-1]["equity"] if equity_curve else initial_capital
    open_position = None
    if position is not None:
        last_row = data.iloc[-1]
        last_price = float(last_row["close"])
        unrealised = position["quantity"] * last_price * (1 - cost_rate) - position["invested"]
        open_position = {
            "entry_date": position["entry_date"],
            "avg_price": _round(position["avg_price"]),
            "quantity": position["quantity"],
            "last_price": _round(last_price),
            "unrealised_pnl": round(unrealised, 2),
            "tranches": position["tranches"],
        }

    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "initial_capital": round(initial_capital, 2),
        "ending_equity": round(final_equity, 2),
        "total_return_pct": round((final_equity / initial_capital - 1) * 100, 2),
        "annualized_return_pct": _annualised(initial_capital, final_equity, equity_curve),
        "max_drawdown_pct": _max_drawdown(equity_curve),
        "win_rate_pct": _win_rate(trades),
        "profit_factor": _profit_factor(trades),
        "trade_count": len(trades),
        "stop_loss_pct": stop_loss_pct,
        "vol_expand_ratio": vol_expand_ratio,
        "vol_shrink_ratio": vol_shrink_ratio,
        "position_pct": position_pct,
        "cost_rate": cost_rate,
        "max_hold_reference_days": MAX_HOLD_REFERENCE,
        "execution": "收盘生成买卖信号，次日开盘成交；T+1，100 股整数倍，含双边费用",
        "open_position": open_position,
        "trades": trades,
        "signal_log": signal_log[-60:],
        "equity_curve": equity_curve,
    }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _validate(
    initial_capital: float,
    stop_loss_pct: float,
    vol_expand_ratio: float,
    vol_shrink_ratio: float,
    position_pct: float,
    cost_rate: float,
) -> None:
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital 必须为正数")
    if not math.isfinite(stop_loss_pct) or not (STOP_LOSS_MIN <= stop_loss_pct <= STOP_LOSS_MAX):
        raise ValueError(f"stop_loss_pct 需在 {STOP_LOSS_MIN} ~ {STOP_LOSS_MAX} 之间")
    if not math.isfinite(vol_expand_ratio) or vol_expand_ratio <= 0:
        raise ValueError("vol_expand_ratio 必须为正数")
    if not math.isfinite(vol_shrink_ratio) or not (0 < vol_shrink_ratio <= 1):
        raise ValueError("vol_shrink_ratio 需在 0 ~ 1 之间")
    if not math.isfinite(position_pct) or not (0 < position_pct <= 1):
        raise ValueError("position_pct 需在 0 ~ 1 之间")
    if not math.isfinite(cost_rate) or not (0 <= cost_rate < 0.1):
        raise ValueError("cost_rate 需在 0 ~ 0.1 之间")


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _round(value: Any, digits: int = 3) -> float | None:
    result = _number(value)
    return round(result, digits) if result is not None else None


def _format_volume(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 100_000_000:
        return f"{value / 100_000_000:.2f} 亿"
    if value >= 10_000:
        return f"{value / 10_000:.2f} 万"
    return f"{value:.0f}"
