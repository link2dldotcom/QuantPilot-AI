"""左侧超跌共振与金字塔分批建仓波段策略。

策略采用"跌幅越深、仓位越重"的金字塔建仓，只使用当日及之前已完成的日线，
信号在收盘生成、次日开盘成交，从而满足 A 股 T+1 规则：

1. 第一笔（30%）：收盘跌破布林下轨或 BIAS20 <= -8%，同时 RSI6 <= 20 且 KDJ 的 J <= 5，
   且成交量低于 VOL_MA10（抛压衰竭）。
2. 第二笔（40%）：首笔后收盘较首笔价再跌 6%（``Close <= Price_1 * 0.94``），
   且 RSI6 <= 15 或出现 MACD 绿柱缩短的底背离迹象。
3. 第三笔（30%）：前两笔后收盘较第二笔价再跌 7%（``Close <= Price_2 * 0.93``），
   且收出长下影线，或大跌后的缩量十字星。

卖出与风控：
* 第一止盈：最高价触及布林中轨（MA20）且收盘高于平均成本 3%，次日开盘减仓 50%；
* 第二止盈：触及布林上轨、RSI6 >= 80，或整体盈利达到 15%，次日开盘清仓；
* 时间止损：建仓满 ``max_hold_days`` 个交易日仍未收回 MA20，次日开盘清仓；
* 硬止损：三笔建满后收盘跌破平均成本 8%，次日开盘无条件清仓。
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

STRATEGY_NAME = "left_side_reversion"
MIN_DAILY_BARS = 80
CHART_BARS = 150
BOLL_PERIOD = 20
BOLL_STD_MULT = 2.0
TRANCHES = (0.30, 0.40, 0.30)
FIRST_TAKE_PROFIT_PCT = 0.03
SECOND_TAKE_PROFIT_PCT = 0.15
RSI_ADD_THRESHOLD = 15.0
RSI_OVERBOUGHT = 80.0
BIAS_MIN = -0.20
BIAS_MAX = -0.02
MAX_LOSS_MIN = 0.03
MAX_LOSS_MAX = 0.15
MAX_HOLD_MIN = 20
MAX_HOLD_MAX = 120

STATE_LABELS = {
    "awaiting_oversold": "等待超跌共振",
    "first_entry_ready": "超跌共振成立，可建首笔 30%",
    "holding_1": "已建首笔，等待二次急跌",
    "add2_ready": "二次急跌到位，可加仓 40%",
    "holding_2": "已建 70%，等待极端恐慌底牌",
    "add3_ready": "极端恐慌出现，可补最后 30%",
    "full_position": "三笔建满，等待反弹止盈",
    "exit_ready": "触发卖出条件，次日开盘执行",
}


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def add_left_side_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """补充 BOLL(20,2)、RSI6、KDJ(9,3,3)、BIAS20、VOL_MA10 与 K 线形态。"""
    data = add_long_term_indicators(bars)
    close = data["close"]
    high = data["high"]
    low = data["low"]

    mid = close.rolling(BOLL_PERIOD, min_periods=BOLL_PERIOD).mean()
    std = close.rolling(BOLL_PERIOD, min_periods=BOLL_PERIOD).std(ddof=0)
    data["boll_mid"] = mid
    data["boll_up"] = mid + BOLL_STD_MULT * std
    data["boll_dn"] = mid - BOLL_STD_MULT * std
    data["bias20"] = (close - data["ma20"]) / data["ma20"].replace(0, np.nan)

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 6, adjust=False, min_periods=6).mean()
    avg_loss = loss.ewm(alpha=1 / 6, adjust=False, min_periods=6).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["rsi6"] = 100 - 100 / (1 + rs)
    data.loc[(avg_loss == 0) & (avg_gain > 0), "rsi6"] = 100

    low9 = low.rolling(9, min_periods=9).min()
    high9 = high.rolling(9, min_periods=9).max()
    span = (high9 - low9).replace(0, np.nan)
    rsv = ((close - low9) / span * 100).fillna(50.0)
    data["kdj_k"] = rsv.ewm(com=2, adjust=False).mean()
    data["kdj_d"] = data["kdj_k"].ewm(com=2, adjust=False).mean()
    data["kdj_j"] = 3 * data["kdj_k"] - 2 * data["kdj_d"]

    data["volume_ma10"] = data["volume"].rolling(10, min_periods=10).mean()
    data["macd_bar"] = 2 * (data["macd_dif"] - data["macd_dea"])

    candle_range = (high - low).replace(0, np.nan)
    body_top = pd.concat([data["open"], close], axis=1).max(axis=1)
    body_bottom = pd.concat([data["open"], close], axis=1).min(axis=1)
    data["body_ratio"] = ((close - data["open"]).abs() / candle_range).clip(upper=1.0)
    data["lower_shadow_ratio"] = ((body_bottom - low) / candle_range).clip(upper=1.0).fillna(0.0)
    data["pct_change"] = close.pct_change(fill_method=None)
    data["prev_pct_change"] = data["pct_change"].shift(1)
    data["prev_volume"] = data["volume"].shift(1)

    # 底背离迹象：股价创近 10 日新低，但 MACD 绿柱较前一日缩短。
    new_low = close <= close.rolling(10, min_periods=10).min()
    data["macd_divergence"] = (
        new_low & (data["macd_bar"] < 0) & (data["macd_bar"] > data["macd_bar"].shift(1))
    )
    return data


# ---------------------------------------------------------------------------
# 规则判定
# ---------------------------------------------------------------------------
def _first_entry(row: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    """第一笔：价格偏离 + 指标超卖 + 抛压衰竭，三者同时成立。"""
    close = _number(row.get("close"))
    boll_dn = _number(row.get("boll_dn"))
    bias20 = _number(row.get("bias20"))
    rsi6 = _number(row.get("rsi6"))
    j_value = _number(row.get("kdj_j"))
    volume = _number(row.get("volume"))
    volume_ma10 = _number(row.get("volume_ma10"))

    boll_ok = close is not None and boll_dn is not None and close < boll_dn
    bias_ok = bias20 is not None and bias20 <= cfg["bias_threshold"]
    entry_mode = cfg.get("entry_mode", "combined")
    if entry_mode == "boll":
        price_ok = boll_ok
    elif entry_mode == "bias":
        price_ok = bias_ok
    else:
        price_ok = boll_ok or bias_ok
    oversold_ok = (
        rsi6 is not None
        and j_value is not None
        and rsi6 <= cfg["rsi_oversold"]
        and j_value <= cfg["j_oversold"]
    )
    volume_ok = volume is not None and volume_ma10 is not None and volume < volume_ma10
    return {
        "price_ok": bool(price_ok),
        "boll_ok": bool(boll_ok),
        "bias_ok": bool(bias_ok),
        "entry_mode": entry_mode,
        "oversold_ok": bool(oversold_ok),
        "volume_ok": bool(volume_ok),
        "passed": bool(price_ok and oversold_ok and volume_ok),
    }


def _second_entry(row: pd.Series, price_1: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """第二笔：较首笔再跌 add_drop_pct，且 RSI6 极低或 MACD 底背离。"""
    close = _number(row.get("close"))
    rsi6 = _number(row.get("rsi6"))
    price_ok = close is not None and close <= price_1 * (1 - cfg["add_drop_pct"])
    rsi_ok = rsi6 is not None and rsi6 <= RSI_ADD_THRESHOLD
    divergence = bool(row.get("macd_divergence"))
    return {
        "price_ok": bool(price_ok),
        "rsi_ok": bool(rsi_ok),
        "divergence": divergence,
        "passed": bool(price_ok and (rsi_ok or divergence)),
    }


def _third_entry(row: pd.Series, price_2: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """第三笔：较第二笔再跌 final_drop_pct，且长下影或大跌后的缩量十字星。"""
    close = _number(row.get("close"))
    price_ok = close is not None and close <= price_2 * (1 - cfg["final_drop_pct"])
    lower_shadow = (_number(row.get("lower_shadow_ratio")) or 0.0) >= 0.5
    body_ratio = _number(row.get("body_ratio")) or 1.0
    volume = _number(row.get("volume"))
    volume_ma10 = _number(row.get("volume_ma10"))
    pct = _number(row.get("pct_change"))
    prev_pct = _number(row.get("prev_pct_change"))
    panic_cross = (
        body_ratio <= 0.1
        and volume is not None
        and volume_ma10 is not None
        and volume < volume_ma10
        and ((pct is not None and pct <= -0.05) or (prev_pct is not None and prev_pct <= -0.05))
    )
    return {
        "price_ok": bool(price_ok),
        "lower_shadow": bool(lower_shadow),
        "panic_cross": bool(panic_cross),
        "passed": bool(price_ok and (lower_shadow or panic_cross)),
    }


def _exit_reason(
    row: pd.Series,
    position: dict[str, Any],
    index: int,
    cfg: dict[str, Any],
) -> tuple[str, int] | None:
    """返回 (离场原因, 卖出数量)；数量为 0 表示全部卖出。"""
    close = _number(row.get("close"))
    high = _number(row.get("high"))
    if close is None or high is None:
        return None
    avg_cost = position["avg_cost"]
    quantity = position["quantity"]

    if position["tranches"] == 1:
        hard_stop_price = position["price_1"] * (1 - cfg["max_loss_pct"])
    elif position["tranches"] == 2:
        hard_stop_price = (position.get("price_2") or avg_cost) * (1 - cfg["max_loss_pct"])
    else:
        hard_stop_price = avg_cost * (1 - cfg["max_loss_pct"])
    if close <= hard_stop_price:
        reason = "系统性破位止损" if position["tranches"] >= 3 else "分批持仓硬止损"
        return reason, 0
    if index - position["first_index"] >= cfg["max_hold_days"]:
        ma20 = _number(row.get("ma20"))
        if ma20 is not None and close < ma20:
            return "时间止损", 0

    ma20 = _number(row.get("ma20"))
    if not position["first_tp_done"] and ma20 is not None and high >= ma20 and close > avg_cost * (1 + FIRST_TAKE_PROFIT_PCT):
        half = int(quantity // 2 // LOT_SIZE) * LOT_SIZE
        return "第一止盈", half if 0 < half < quantity else 0

    boll_up = _number(row.get("boll_up"))
    rsi6 = _number(row.get("rsi6"))
    if (
        (boll_up is not None and high >= boll_up)
        or (rsi6 is not None and rsi6 >= RSI_OVERBOUGHT)
        or close >= avg_cost * (1 + SECOND_TAKE_PROFIT_PCT)
    ):
        return "第二止盈", 0
    return None


# ---------------------------------------------------------------------------
# 状态机（分析与回测共用）
# ---------------------------------------------------------------------------
def _simulate(data: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    data = prepare_execution_bars(data)
    capital = float(cfg["initial_capital"])
    budget = capital * cfg["position_pct"]
    tranche_amounts = [budget * ratio for ratio in TRANCHES]
    cash = capital
    position: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    log: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    warmup = 60

    for index in range(len(data)):
        row = data.iloc[index]
        trade_date = pd.Timestamp(row["trade_date"])
        open_price = float(row["open"])
        high_price = float(row["high"])
        close_price = float(row["close"])

        # ---- 1. 执行前一日收盘的委托 --------------------------------------
        if pending is not None and index >= warmup:
            if pending["side"] == "buy":
                if not can_execute(row, "buy"):
                    continue
                quantity, fill_price, cost = buy_fill(
                    cash,
                    open_price,
                    budget_ratio=pending["amount"] / capital,
                    buy_commission=cfg["cost_rate"],
                )
                if quantity > 0:
                    cash -= cost
                    if position is None:
                        position = {
                            "quantity": quantity,
                            "invested": cost,
                            "avg_cost": fill_price,
                            "tranches": 1,
                            "price_1": open_price,
                            "price_2": None,
                            "entry_date": trade_date.date().isoformat(),
                            "first_index": index,
                            "first_tp_done": False,
                        }
                    else:
                        total_quantity = position["quantity"] + quantity
                        position["avg_cost"] = (
                            position["avg_cost"] * position["quantity"] + fill_price * quantity
                        ) / total_quantity
                        position["quantity"] = total_quantity
                        position["invested"] += cost
                        position["tranches"] += 1
                        if position["tranches"] == 2:
                            position["price_2"] = open_price
                    log.append({
                        "trade_date": trade_date.date().isoformat(),
                        "action": pending["action"],
                        "price": _round(fill_price),
                        "detail": pending["detail"],
                    })
            elif pending["side"] == "sell" and position is not None:
                if not can_execute(row, "sell"):
                    equity_curve.append({
                        "trade_date": trade_date.date().isoformat(),
                        "equity": round(cash + (position["quantity"] * close_price if position else 0.0), 2),
                    })
                    continue
                quantity = pending["quantity"] or position["quantity"]
                quantity = min(quantity, position["quantity"])
                if quantity > 0:
                    old_quantity = position["quantity"]
                    entry_cost_for_quantity = position["invested"] * quantity / old_quantity
                    exit_price, proceeds = sell_fill(
                        quantity,
                        open_price,
                        sell_commission=cfg["cost_rate"],
                    )
                    cash += proceeds
                    trade = _close_trade(
                        {"date": position["entry_date"], "price": position["avg_cost"]},
                        trade_date,
                        exit_price,
                        quantity,
                        pending["reason"],
                        0.0,
                    )
                    pnl = proceeds - entry_cost_for_quantity
                    trade["pnl"] = round(pnl, 2)
                    trade["return_pct"] = round(pnl / entry_cost_for_quantity * 100, 2)
                    trade["tranches"] = position["tranches"]
                    trades.append(trade)
                    log.append({
                        "trade_date": trade_date.date().isoformat(),
                        "action": "sell",
                        "price": _round(exit_price),
                        "detail": pending["detail"],
                    })
                    position["quantity"] -= quantity
                    if position["quantity"] <= 0:
                        position = None
                    elif pending["reason"] == "第一止盈":
                        position["first_tp_done"] = True
            pending = None

        # ---- 2. 收盘风控与止盈 --------------------------------------------
        if position is not None and pending is None and index >= warmup:
            exit_plan = _exit_reason(row, position, index, cfg)
            if exit_plan is not None:
                reason, quantity = exit_plan
                pending = {
                    "side": "sell",
                    "reason": reason,
                    "quantity": quantity,
                    "detail": f"{reason}，次日开盘卖出 {'全部' if quantity == 0 else '50%'}",
                }

        # ---- 3. 建仓与加仓 ------------------------------------------------
        if pending is None and index >= warmup:
            if position is None:
                entry = _first_entry(row, cfg)
                if entry["passed"]:
                    pending = {
                        "side": "buy",
                        "action": "buy",
                        "amount": tranche_amounts[0],
                        "detail": "超跌共振（价格偏离 + 指标超卖 + 抛压衰竭），次日开盘买入 30%",
                    }
            elif position["tranches"] == 1:
                add = _second_entry(row, position["price_1"], cfg)
                if add["passed"]:
                    pending = {
                        "side": "buy",
                        "action": "add2",
                        "amount": tranche_amounts[1],
                        "detail": "较首笔再跌 6% 且 RSI6 极低/底背离，次日开盘加仓 40%",
                    }
            elif position["tranches"] == 2:
                add = _third_entry(row, position["price_2"] or 0.0, cfg)
                if add["passed"]:
                    pending = {
                        "side": "buy",
                        "action": "add3",
                        "amount": tranche_amounts[2],
                        "detail": "较第二笔再跌 7% 且长下影/大跌缩量十字星，次日开盘补 30%",
                    }

        equity_curve.append({
            "trade_date": trade_date.date().isoformat(),
            "equity": round(cash + (position["quantity"] * close_price if position else 0.0), 2),
        })

    return {
        "cash": cash,
        "position": position,
        "pending": pending,
        "trades": trades,
        "signal_log": log,
        "equity_curve": equity_curve,
    }


# ---------------------------------------------------------------------------
# 分析输出
# ---------------------------------------------------------------------------
def analyze_left_side(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    bias_threshold: float = -0.08,
    rsi_oversold: float = 20,
    add_drop_pct: float = 0.06,
    final_drop_pct: float = 0.07,
    max_loss_pct: float = 0.08,
    max_hold_days: int = 60,
    position_pct: float = 0.30,
    cost_rate: float = 0.001,
    entry_mode: str = "combined",
) -> dict[str, Any]:
    cfg = _build_cfg(
        initial_capital,
        bias_threshold,
        rsi_oversold,
        add_drop_pct,
        final_drop_pct,
        max_loss_pct,
        max_hold_days,
        position_pct,
        cost_rate,
        entry_mode,
    )
    data = add_left_side_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"左侧交易策略至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")

    result = _simulate(data, cfg)
    last_index = len(data) - 1
    last = data.iloc[last_index]
    position = result["position"]
    pending = result["pending"]
    entry = _first_entry(last, cfg)

    stage, note = _resolve_stage(data, last_index, position, pending, entry, cfg)
    plan = _build_plan(last, data, position, cfg)
    signal = _build_signal(stage, note)

    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "entry_mode": cfg["entry_mode"],
        "as_of_date": pd.Timestamp(last["trade_date"]).date().isoformat(),
        "bar_count": int(len(data)),
        "indicators": _serialise_indicators(last),
        "state": {
            "stage": stage,
            "stage_label": STATE_LABELS[stage],
            "tranche_count": position["tranches"] if position else 0,
            "price_1": _round(position["price_1"]) if position else None,
            "price_2": _round(position.get("price_2")) if position else None,
            "avg_cost": _round(position["avg_cost"]) if position else None,
            "hold_days": int(last_index - position["first_index"]) if position else 0,
            "first_tp_done": bool(position["first_tp_done"]) if position else False,
            "note": note,
        },
        "checks": _build_checks(last, position, pending, cfg),
        "signal": signal,
        "plan": plan,
        "chart": _serialise_chart(data, result["signal_log"]),
    }


def _resolve_stage(
    data: pd.DataFrame,
    last_index: int,
    position: dict[str, Any] | None,
    pending: dict[str, Any] | None,
    entry: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[str, str]:
    last = data.iloc[last_index]
    if pending is not None and pending["side"] == "sell":
        return "exit_ready", f"{pending['reason']}已触发，次日开盘按计划卖出。"
    if position is None:
        if entry["passed"]:
            return "first_entry_ready", "价格偏离、指标超卖与抛压衰竭同时成立，可在次日开盘建立首笔 30% 仓位。"
        return (
            "awaiting_oversold",
            "当前未同时满足「跌破布林下轨或 BIAS20 ≤ -8%」「RSI6 ≤ 超卖阈值且 J ≤ 5」「成交量低于 VOL_MA10」。",
        )
    if position["tranches"] == 1:
        add = _second_entry(last, position["price_1"], cfg)
        if add["passed"]:
            return "add2_ready", "较首笔已再跌 6%，且 RSI6 极低或 MACD 底背离，可加仓 40%。"
        return "holding_1", "首笔已建，等待股价较首笔再跌 6% 且指标极端后加仓。"
    if position["tranches"] == 2:
        add = _third_entry(last, position["price_2"] or 0.0, cfg)
        if add["passed"]:
            return "add3_ready", "较第二笔已再跌 7%，且出现长下影或大跌后缩量十字星，可补最后 30%。"
        return "holding_2", "前两笔已建（70%），等待极端恐慌后补最后 30%。"
    return "full_position", "三笔建满，等待反弹至 MA20 或布林上轨兑现止盈。"


def _build_checks(
    last: pd.Series,
    position: dict[str, Any] | None,
    pending: dict[str, Any] | None,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    entry = _first_entry(last, cfg)
    bias20 = _number(last.get("bias20"))
    close = _number(last.get("close"))
    boll_dn = _number(last.get("boll_dn"))
    rsi6 = _number(last.get("rsi6"))
    j_value = _number(last.get("kdj_j"))
    volume = _number(last.get("volume"))
    volume_ma10 = _number(last.get("volume_ma10"))
    ma20 = _number(last.get("ma20"))
    high = _number(last.get("high"))
    boll_up = _number(last.get("boll_up"))

    stage1 = [
        {
            "label": (
                "收盘跌破布林下轨（BOLL模式）"
                if cfg["entry_mode"] == "boll"
                else f"BIAS20 ≤ {cfg['bias_threshold']:.0%}（BIAS模式）"
                if cfg["entry_mode"] == "bias"
                else f"BOLL/BIAS分离共振：跌破布林下轨或 BIAS20 ≤ {cfg['bias_threshold']:.0%}"
            ),
            "passed": entry["price_ok"],
            "detail": f"收盘 {_round(close)} / 下轨 {_round(boll_dn)} / BIAS20 {_format_pct(bias20)}",
        },
        {
            "label": f"RSI6 ≤ {cfg['rsi_oversold']:g} 且 J ≤ {cfg['j_oversold']:g}",
            "passed": entry["oversold_ok"],
            "detail": f"RSI6 {_round(rsi6, 1)} / J {_round(j_value, 1)}",
        },
        {
            "label": "成交量低于 VOL_MA10（抛压衰竭）",
            "passed": entry["volume_ok"],
            "detail": f"成交量 {_format_volume(volume)} / VOL_MA10 {_format_volume(volume_ma10)}",
        },
    ]

    if position is not None and position["tranches"] == 1:
        add2 = _second_entry(last, position["price_1"], cfg)
        stage2 = [
            {
                "label": f"较首笔价再跌 {cfg['add_drop_pct']:.0%}",
                "passed": add2["price_ok"],
                "detail": f"收盘 {_round(close)} / 触发价 {_round(position['price_1'] * (1 - cfg['add_drop_pct']))}",
            },
            {
                "label": "RSI6 ≤ 15 或 MACD 底背离",
                "passed": add2["rsi_ok"] or add2["divergence"],
                "detail": f"RSI6 {_round(rsi6, 1)} / 底背离 {'是' if add2['divergence'] else '否'}",
            },
        ]
    elif position is not None and position["tranches"] >= 2:
        stage2 = [
            {"label": "第二笔已建立（40%）", "passed": True, "detail": f"第二笔价 {_round(position.get('price_2'))}"},
            {"label": "整体均价已摊低", "passed": True, "detail": f"当前均价 {_round(position['avg_cost'])}"},
        ]
    else:
        stage2 = [
            {"label": f"较首笔价再跌 {cfg['add_drop_pct']:.0%}", "passed": None, "detail": "尚未建立首笔仓位"},
            {"label": "RSI6 ≤ 15 或 MACD 底背离", "passed": None, "detail": "尚未建立首笔仓位"},
        ]

    if position is not None and position["tranches"] == 2:
        add3 = _third_entry(last, position["price_2"] or 0.0, cfg)
        stage3 = [
            {
                "label": f"较第二笔价再跌 {cfg['final_drop_pct']:.0%}",
                "passed": add3["price_ok"],
                "detail": f"收盘 {_round(close)} / 触发价 {_round((position['price_2'] or 0) * (1 - cfg['final_drop_pct']))}",
            },
            {
                "label": "长下影线，或大跌后缩量十字星",
                "passed": add3["lower_shadow"] or add3["panic_cross"],
                "detail": f"下影占比 {_format_pct(_number(last.get('lower_shadow_ratio')))} / 十字星 {'是' if add3['panic_cross'] else '否'}",
            },
        ]
    elif position is not None and position["tranches"] >= 3:
        stage3 = [
            {"label": "第三笔已建立（30%）", "passed": True, "detail": "金字塔建仓完成"},
            {"label": "进入止盈管理", "passed": True, "detail": "按 MA20 / 布林上轨分批兑现"},
        ]
    else:
        stage3 = [
            {"label": f"较第二笔价再跌 {cfg['final_drop_pct']:.0%}", "passed": None, "detail": "尚未建立第二笔仓位"},
            {"label": "长下影线，或大跌后缩量十字星", "passed": None, "detail": "尚未建立第二笔仓位"},
        ]

    avg_cost = position["avg_cost"] if position else None
    stage4 = [
        {
            "label": "第一止盈：高点触及 MA20 且收盘高于均价 3%",
            "passed": None if avg_cost is None else (
                ma20 is not None and high is not None and high >= ma20
                and close is not None and close > avg_cost * (1 + FIRST_TAKE_PROFIT_PCT)
            ),
            "detail": (
                f"最高 {_round(high)} / MA20 {_round(ma20)} / 均价 {_round(avg_cost)}"
                if avg_cost is not None else "尚未建仓"
            ),
        },
        {
            "label": "第二止盈：触及布林上轨、RSI6 ≥ 80 或盈利 15%",
            "passed": None if avg_cost is None else (
                (boll_up is not None and high is not None and high >= boll_up)
                or (rsi6 is not None and rsi6 >= RSI_OVERBOUGHT)
                or (close is not None and close >= avg_cost * (1 + SECOND_TAKE_PROFIT_PCT))
            ),
            "detail": (
                f"上轨 {_round(boll_up)} / RSI6 {_round(rsi6, 1)} / 盈利 "
                f"{_format_pct(close / avg_cost - 1 if close and avg_cost else None)}"
                if avg_cost is not None else "尚未建仓"
            ),
        },
        {
            "label": f"硬止损：满仓后跌破均价 {cfg['max_loss_pct']:.0%}，或满 {cfg['max_hold_days']} 日未收回 MA20",
            "passed": None if avg_cost is None else False,
            "detail": (
                f"止损价 {_round(avg_cost * (1 - cfg['max_loss_pct']))} / 已持仓 "
                f"{position['tranches']} 笔" if avg_cost is not None else "尚未建仓"
            ),
        },
    ]

    if pending is not None and pending["side"] == "sell":
        stage4.insert(0, {
            "label": f"{pending['reason']}已触发",
            "passed": True,
            "detail": pending["detail"],
        })

    return [
        {"stage": "阶段一 · 超跌共振（首笔 30%）", "tone": "breakout", "items": stage1},
        {"stage": "阶段二 · 二次急跌加码（40%）", "tone": "pullback", "items": stage2},
        {"stage": "阶段三 · 极端恐慌底牌（30%）", "tone": "entry", "items": stage3},
        {"stage": "阶段四 · 止盈与风控", "tone": "exit", "items": stage4},
    ]


def _build_signal(stage: str, note: str) -> dict[str, Any]:
    mapping = {
        "first_entry_ready": ("buy_first", "首笔 30% 建仓"),
        "add2_ready": ("buy_add2", "加仓 40%"),
        "add3_ready": ("buy_add3", "补仓 30%"),
        "exit_ready": ("sell", "执行卖出"),
        "holding_1": ("hold", "持有首笔"),
        "holding_2": ("hold", "持有 70%"),
        "full_position": ("hold", "满仓持有"),
        "awaiting_oversold": ("wait", "等待超跌共振"),
    }
    action, title = mapping.get(stage, ("wait", "等待信号"))
    return {"action": action, "title": title, "detail": note}


def _build_plan(
    last: pd.Series,
    data: pd.DataFrame,
    position: dict[str, Any] | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    close = _number(last.get("close")) or 0.0
    budget = float(cfg["initial_capital"]) * cfg["position_pct"]
    reference = position["avg_cost"] if position else close
    price_1 = position["price_1"] if position else reference
    price_2 = (position.get("price_2") or price_1 * (1 - cfg["add_drop_pct"])) if position else price_1 * (1 - cfg["add_drop_pct"])
    ma20 = _number(last.get("ma20"))
    boll_up = _number(last.get("boll_up"))

    quantities = [
        _affordable_quantity(budget * ratio, reference, cfg["cost_rate"]) for ratio in TRANCHES
    ]
    return {
        "position_pct": cfg["position_pct"],
        "planned_amount": round(budget, 2),
        "tranche_ratios": list(TRANCHES),
        "tranche_amounts": [round(budget * ratio, 2) for ratio in TRANCHES],
        "tranche_quantities": quantities,
        "reference_price": round(reference, 3),
        "price_1": _round(price_1),
        "price_2_trigger": _round(price_1 * (1 - cfg["add_drop_pct"])),
        "price_3_trigger": _round(price_2 * (1 - cfg["final_drop_pct"])),
        "first_tp_price": _round(max(ma20 or 0.0, reference * (1 + FIRST_TAKE_PROFIT_PCT))),
        "second_tp_price": _round(max(boll_up or 0.0, reference * (1 + SECOND_TAKE_PROFIT_PCT))),
        "stop_price": _round(reference * (1 - cfg["max_loss_pct"])),
        "max_loss_pct": cfg["max_loss_pct"],
        "max_hold_days": cfg["max_hold_days"],
        "execution": "收盘确认信号，次日开盘按 100 股整数倍成交；T+1，买入当日不可卖出",
    }


def _serialise_indicators(row: pd.Series) -> dict[str, Any]:
    keys = (
        "close",
        "ma20",
        "ma60",
        "boll_mid",
        "boll_up",
        "boll_dn",
        "bias20",
        "rsi6",
        "rsi14",
        "kdj_k",
        "kdj_d",
        "kdj_j",
        "macd_dif",
        "macd_dea",
        "macd_bar",
        "volume",
        "volume_ma10",
    )
    return {key: _round(row.get(key)) for key in keys}


def _serialise_chart(data: pd.DataFrame, log: list[dict[str, Any]]) -> dict[str, Any]:
    window = data.tail(CHART_BARS)
    points = [
        {
            "trade_date": pd.Timestamp(row.trade_date).date().isoformat(),
            "close": round(float(row.close), 3),
            "ma20": _round(row.ma20),
            "ma60": _round(row.ma60),
            "boll_up": _round(row.boll_up),
            "boll_dn": _round(row.boll_dn),
        }
        for row in window.itertuples()
    ]
    dates = {point["trade_date"] for point in points}
    markers: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in log[-40:]:
        action = entry["action"]
        if action == "buy":
            kind, label = "entry", "首笔"
        elif action == "add2":
            kind, label = "add", "加仓"
        elif action == "add3":
            kind, label = "final", "满仓"
        elif action == "sell":
            kind, label = "exit", "卖出"
        else:
            continue
        key = (entry["trade_date"], kind)
        if entry["trade_date"] in dates and key not in seen:
            seen.add(key)
            markers.append({"trade_date": entry["trade_date"], "kind": kind, "label": label})
    return {"points": points, "markers": markers}


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------
def backtest_left_side(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    bias_threshold: float = -0.08,
    rsi_oversold: float = 20,
    add_drop_pct: float = 0.06,
    final_drop_pct: float = 0.07,
    max_loss_pct: float = 0.08,
    max_hold_days: int = 60,
    position_pct: float = 0.30,
    cost_rate: float = 0.001,
    entry_mode: str = "combined",
) -> dict[str, Any]:
    """按左侧金字塔状态机回测：收盘出信号，次日开盘成交，遵守 T+1 与 100 股整数倍。"""
    cfg = _build_cfg(
        initial_capital,
        bias_threshold,
        rsi_oversold,
        add_drop_pct,
        final_drop_pct,
        max_loss_pct,
        max_hold_days,
        position_pct,
        cost_rate,
        entry_mode,
    )
    data = add_left_side_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"左侧交易回测至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")

    result = _simulate(data, cfg)
    position = result["position"]
    equity_curve = result["equity_curve"]
    trades = result["trades"]
    final_equity = equity_curve[-1]["equity"] if equity_curve else initial_capital
    last_row = data.iloc[-1]
    last_price = float(last_row["close"])

    open_position = None
    if position is not None:
        open_position = {
            "entry_date": position["entry_date"],
            "avg_price": _round(position["avg_cost"]),
            "quantity": position["quantity"],
            "last_price": _round(last_price),
            "unrealised_pnl": round(
                position["quantity"] * (last_price * (1 - cfg["cost_rate"]) - position["avg_cost"]),
                2,
            ),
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
        "avg_hold_days": _average_hold_days(trades),
        "bias_threshold": cfg["bias_threshold"],
        "rsi_oversold": cfg["rsi_oversold"],
        "add_drop_pct": cfg["add_drop_pct"],
        "final_drop_pct": cfg["final_drop_pct"],
        "max_loss_pct": cfg["max_loss_pct"],
        "max_hold_days": cfg["max_hold_days"],
        "position_pct": cfg["position_pct"],
        "cost_rate": cfg["cost_rate"],
        "execution": "收盘生成买卖信号，次日开盘成交；T+1，100 股整数倍，含双边费用",
        "open_position": open_position,
        "trades": trades,
        "signal_log": result["signal_log"][-60:],
        "equity_curve": equity_curve,
    }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _build_cfg(
    initial_capital: float,
    bias_threshold: float,
    rsi_oversold: float,
    add_drop_pct: float,
    final_drop_pct: float,
    max_loss_pct: float,
    max_hold_days: int,
    position_pct: float,
    cost_rate: float,
    entry_mode: str = "combined",
) -> dict[str, Any]:
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital 必须为正数")
    if not math.isfinite(bias_threshold) or not (BIAS_MIN <= bias_threshold <= BIAS_MAX):
        raise ValueError(f"bias_threshold 需在 {BIAS_MIN} ~ {BIAS_MAX} 之间")
    if not math.isfinite(rsi_oversold) or not (5 <= rsi_oversold <= 40):
        raise ValueError("rsi_oversold 需在 5 ~ 40 之间")
    if not math.isfinite(add_drop_pct) or not (0.02 <= add_drop_pct <= 0.15):
        raise ValueError("add_drop_pct 需在 0.02 ~ 0.15 之间")
    if not math.isfinite(final_drop_pct) or not (0.02 <= final_drop_pct <= 0.15):
        raise ValueError("final_drop_pct 需在 0.02 ~ 0.15 之间")
    if not math.isfinite(max_loss_pct) or not (MAX_LOSS_MIN <= max_loss_pct <= MAX_LOSS_MAX):
        raise ValueError(f"max_loss_pct 需在 {MAX_LOSS_MIN} ~ {MAX_LOSS_MAX} 之间")
    if not isinstance(max_hold_days, int) or not (MAX_HOLD_MIN <= max_hold_days <= MAX_HOLD_MAX):
        raise ValueError(f"max_hold_days 需在 {MAX_HOLD_MIN} ~ {MAX_HOLD_MAX} 之间")
    if not math.isfinite(position_pct) or not (0 < position_pct <= 1):
        raise ValueError("position_pct 需在 0 ~ 1 之间")
    if not math.isfinite(cost_rate) or not (0 <= cost_rate < 0.1):
        raise ValueError("cost_rate 需在 0 ~ 0.1 之间")
    if entry_mode not in {"combined", "boll", "bias"}:
        raise ValueError("entry_mode 只能为 combined、boll 或 bias")
    return {
        "initial_capital": float(initial_capital),
        "bias_threshold": float(bias_threshold),
        "rsi_oversold": float(rsi_oversold),
        "j_oversold": 5.0,
        "add_drop_pct": float(add_drop_pct),
        "final_drop_pct": float(final_drop_pct),
        "max_loss_pct": float(max_loss_pct),
        "max_hold_days": int(max_hold_days),
        "position_pct": float(position_pct),
        "cost_rate": float(cost_rate),
        "entry_mode": entry_mode,
    }


def _affordable_quantity(amount: float, price: float, cost_rate: float) -> int:
    if price <= 0 or amount <= 0:
        return 0
    return int(amount // (price * (1 + cost_rate)) // LOT_SIZE) * LOT_SIZE


def _average_hold_days(trades: list[dict[str, Any]]) -> float | None:
    """按交易日计算单笔平均持仓天数。"""
    if not trades:
        return None
    spans = [
        int(np.busday_count(trade["entry_date"], trade["exit_date"]))
        for trade in trades
        if trade.get("entry_date") and trade.get("exit_date")
    ]
    if not spans:
        return None
    return round(sum(spans) / len(spans), 1)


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


def _format_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"
