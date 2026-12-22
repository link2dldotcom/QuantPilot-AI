"""量比 + 换手率 + 均线策略（日线）.

依据《A股日线交易口诀：量比 + 换手率 + 均线》把最新日线归类到九个阶段，
并给出买入 / 观望 / 减仓信号。量比为“当日成交量 ÷ 前5日均量”的日线近似，
换手率用个股自身 20 日均换手做相对比较，均线使用 MA5/MA10/MA20/MA55。
"""

from __future__ import annotations

import pandas as pd

from app.indicators import add_indicators
from app.overheat import evaluate_overheat, volume_5_20_ratio

STRATEGY_NAME = "volume_turnover_ma"
MIN_BARS = 60
BUDGET_PCT = 0.20
DEFAULT_CAPITAL = 100_000.0
BREAKOUT_VOLUME_RATIO = 1.5
BREAKOUT_TURNOVER_RATIO = 1.2
SURGE_VOLUME_RATIO = 1.2
SURGE_TURNOVER_RATIO = 1.1
SHRINK_VOLUME_RATIO = 0.8
HIGH_POSITION_GAIN = 0.50
HIGH_POSITION_PREMIUM = 0.15
HIGH_VOLUME_RATIO = 2.0
LOW_POSITION_GAIN = 0.30

STAGES = {
    "bottom_base": ("底部整理", "缩量低换手，均线渐粘合"),
    "bottom_start": ("底部启动", "放量增换手，股价穿均线"),
    "volume_up": ("放量上涨", "量增价涨，均线向上"),
    "trend_continue": ("趋势延续", "多头排列，顺势观察"),
    "shrink_pullback": ("缩量回调", "量缩换手降，均线看支撑"),
    "sideways": ("横盘整理", "量缩均线粘，等待方向选"),
    "volume_breakout": ("放量突破", "量比换手增，突破看确认"),
    "high_stall": ("高位滞涨", "巨量高换手，谨防筹码松动"),
    "trend_break": ("趋势破坏", "放量跌破位，均线转空头"),
    "unknown": ("结构未明", "量价与均线未落入九阶段口诀"),
}

BUY_STAGES = {"bottom_start", "volume_up", "volume_breakout", "trend_continue"}
EXIT_STAGES = {"high_stall", "trend_break"}


def _num(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def _ma_alignment(last: pd.Series) -> tuple[bool, bool, float | None]:
    """Return (bullish_alignment, bearish_alignment, ma_spread)."""
    mas = [
        _num(last.get("ma5")),
        _num(last.get("ma10")),
        _num(last.get("ma20")),
        _num(last.get("ma55")),
    ]
    close = _num(last.get("close"))
    if any(value is None for value in mas) or not close:
        return False, False, None
    bullish = mas[0] > mas[1] > mas[2] > mas[3]
    bearish = mas[0] < mas[1] < mas[2] < mas[3]
    spread = (max(mas) - min(mas)) / close
    return bullish, bearish, spread


def _classify_stage(metrics: dict) -> str:
    """按九阶段优先级归类，先命中先返回。"""
    volume_ratio = metrics["volume_ratio"]
    turnover_relative = metrics["turnover_relative"]
    change_pct = metrics["change_pct"]
    close = metrics["close"]
    ma5 = metrics["ma5"]
    ma10 = metrics["ma10"]
    ma20 = metrics["ma20"]
    ma55 = metrics["ma55"]
    ma20_slope = metrics["ma20_slope5"]
    position = metrics["position_from_low"]
    premium_ma20 = metrics["premium_ma20"]
    ma_spread = metrics["ma_spread"]
    range20 = metrics["range20_pct"]
    breakout = metrics["breakout20"]
    bullish_ma = metrics["bullish_ma"]

    def at_least(value: float | None, threshold: float) -> bool:
        return value is not None and value >= threshold

    def below(value: float | None, threshold: float) -> bool:
        return value is not None and value < threshold

    # 9. 趋势破坏：放量跌破关键均线、均线转空，或下跌高换手（恐慌抛售）
    if change_pct is not None and change_pct <= -5 and (
        at_least(turnover_relative, 1.0) or at_least(volume_ratio, 1.2)
    ):
        return "trend_break"
    if (
        ma55 is not None
        and ma20 is not None
        and close < ma55
        and ma20 < ma55
        and (at_least(volume_ratio, SURGE_VOLUME_RATIO) or at_least(turnover_relative, SURGE_TURNOVER_RATIO))
    ):
        return "trend_break"
    # 8. 高位滞涨：位置高、乖离大、巨量高换手但价格不涨
    if (
        position is not None
        and position >= HIGH_POSITION_GAIN
        and premium_ma20 is not None
        and premium_ma20 >= HIGH_POSITION_PREMIUM
        and at_least(volume_ratio, HIGH_VOLUME_RATIO)
        and at_least(turnover_relative, SURGE_TURNOVER_RATIO)
        and change_pct is not None
        and change_pct <= 1.0
    ):
        return "high_stall"
    # 2. 底部启动：低位、放量增换手、股价穿均线
    if (
        position is not None
        and position <= LOW_POSITION_GAIN
        and at_least(volume_ratio, BREAKOUT_VOLUME_RATIO)
        and at_least(turnover_relative, BREAKOUT_TURNOVER_RATIO)
        and ma20 is not None
        and close > ma20
    ):
        return "bottom_start"
    # 7. 放量突破：突破前20日高点，均线向上
    if (
        breakout
        and at_least(volume_ratio, BREAKOUT_VOLUME_RATIO)
        and at_least(turnover_relative, BREAKOUT_TURNOVER_RATIO)
        and ma20_slope is not None
        and ma20_slope > 0
    ):
        return "volume_breakout"
    # 3. 放量上涨：量增价涨，价格站上 MA20
    if (
        at_least(volume_ratio, SURGE_VOLUME_RATIO)
        and at_least(turnover_relative, SURGE_TURNOVER_RATIO)
        and change_pct is not None
        and change_pct > 0
        and ma20 is not None
        and close > ma20
    ):
        return "volume_up"
    # 4. 趋势延续：多头排列（或短期均线多头）且 MA20 向上，当日未出现放量下杀
    if (
        (change_pct is None or change_pct > -3)
        and ma20_slope is not None
        and ma20_slope > 0
    ):
        short_bullish = (
            ma5 is not None
            and ma10 is not None
            and ma20 is not None
            and ma5 > ma10 > ma20
        )
        if bullish_ma or (short_bullish and (ma20 is None or close > ma20)):
            return "trend_continue"
    # 5. 缩量回调：缩量、价格仍在 MA20 附近获得支撑
    if (
        below(volume_ratio, SHRINK_VOLUME_RATIO)
        and change_pct is not None
        and change_pct <= 0
        and ma20 is not None
        and close >= ma20 * 0.97
        and (below(turnover_relative, 1.1) or turnover_relative is None)
    ):
        return "shrink_pullback"
    # 6. 横盘整理：20日振幅小、量能收敛、均线粘合
    if (
        below(volume_ratio, 1.0)
        and range20 is not None
        and range20 <= 10
        and ma_spread is not None
        and ma_spread <= 0.04
    ):
        return "sideways"
    # 1. 底部整理：低位、缩量低换手、均线粘合
    if (
        position is not None
        and position <= 0.20
        and below(volume_ratio, 1.2)
        and below(turnover_relative, 1.2)
        and ma_spread is not None
        and ma_spread <= 0.06
    ):
        return "bottom_base"
    return "unknown"


def _stage_action(stage: str, position_quantity: int) -> tuple[str, str]:
    if stage in EXIT_STAGES:
        return "sell", "风险观察"
    if stage in BUY_STAGES:
        return "buy_watch", "买入观察"
    if stage == "shrink_pullback":
        return ("hold", "持有观察") if position_quantity > 0 else ("wait", "等待企稳")
    return ("hold", "持有观察") if position_quantity > 0 else ("wait", "等待方向")


def analyze_volume_turnover_ma(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    position_quantity: int = 0,
    initial_capital: float = DEFAULT_CAPITAL,
) -> dict:
    if bars.empty:
        raise ValueError("No daily bars available")
    if len(bars) < MIN_BARS:
        raise ValueError(
            f"量比换手均线策略至少需要 {MIN_BARS} 根日线，当前只有 {len(bars)} 根"
        )
    data = add_indicators(bars)
    last = data.iloc[-1]
    prev = data.iloc[-2]
    close = _num(last.get("close"))
    prev_close = _num(prev.get("close"))
    if not close or not prev_close:
        raise ValueError("收盘价数据缺失")
    change_pct = (close / prev_close - 1) * 100

    volume_ratio = _num(last.get("volume_ratio_5d"))
    turnover = _num(last.get("turnover_rate"))
    turnover_relative = _num(last.get("turnover_relative"))
    ma5 = _num(last.get("ma5"))
    ma10 = _num(last.get("ma10"))
    ma20 = _num(last.get("ma20"))
    ma55 = _num(last.get("ma55"))
    ma20_slope = _num(last.get("ma20_slope5"))
    low60 = float(data["low"].tail(60).min())
    position_from_low = close / low60 - 1 if low60 else None
    premium_ma20 = close / ma20 - 1 if ma20 else None
    high_20d_prev = _num(last.get("high_20d_prev"))
    breakout20 = high_20d_prev is not None and close > high_20d_prev
    range20 = _num(last.get("price_range_20d_pct"))
    bullish_ma, bearish_ma, ma_spread = _ma_alignment(last)
    volume_5_20 = volume_5_20_ratio(data)

    metrics = {
        "close": close,
        "change_pct": change_pct,
        "volume_ratio": volume_ratio,
        "turnover_rate": turnover,
        "turnover_relative": turnover_relative,
        "ma5": ma5,
        "ma10": ma10,
        "ma20": ma20,
        "ma55": ma55,
        "ma20_slope5": ma20_slope,
        "position_from_low": position_from_low,
        "premium_ma20": premium_ma20,
        "breakout20": breakout20,
        "range20_pct": range20,
        "bullish_ma": bullish_ma,
        "bearish_ma": bearish_ma,
        "ma_spread": ma_spread,
        "volume_5_20": volume_5_20,
    }
    stage = _classify_stage(metrics)
    stage_name, stage_mnemonic = STAGES[stage]
    if stage == "trend_continue" and not bullish_ma:
        stage_mnemonic = "短期均线多头（MA5>MA10>MA20），MA55 尚未形成支撑"
    action, signal_title = _stage_action(stage, position_quantity)
    overheat = evaluate_overheat(
        premium_ma20=premium_ma20,
        turnover_relative=turnover_relative,
        volume_5_20=volume_5_20,
    )
    if action == "buy_watch" and overheat["overheated"]:
        action = "wait"
        signal_title = "过热降温，观察不买入"
    suggested_quantity = 0
    if action == "buy_watch":
        budget = initial_capital * BUDGET_PCT
        suggested_quantity = int(budget / (close * 1.001) / 100) * 100

    def fmt(value: float | None, suffix: str = "", digits: int = 2) -> str:
        return "—" if value is None else f"{value:.{digits}f}{suffix}"

    detail = (
        f"九阶段判定：{stage_name}（{stage_mnemonic}）。"
        f"量比 {fmt(volume_ratio)}，换手率 {fmt(turnover, '%')}"
        f"（相对20日均换手 {fmt(turnover_relative)} 倍），"
        f"收盘 {fmt(close)}（{change_pct:+.2f}%），"
        f"MA5/10/20/55 = {fmt(ma5)}/{fmt(ma10)}/{fmt(ma20)}/{fmt(ma55)}，"
        f"距60日低点 {fmt(None if position_from_low is None else position_from_low * 100, '%', 1)}。"
    )
    if action == "buy_watch":
        detail += f"按 20% 仓位计划买入约 {suggested_quantity} 股，跌破 MA20/MA55 或进入高位滞涨时复核。"
    elif action == "sell":
        detail += "先控风险，再谈反弹；不构成投资建议。"
    if overheat["overheated"]:
        detail += (
            "过热过滤："
            + "；".join(overheat["hits"])
            + "，短线已透支，降级为观察不买入。"
        )

    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "as_of_date": pd.Timestamp(last["trade_date"]).date().isoformat(),
        "close": close,
        "stage": stage,
        "stage_name": stage_name,
        "stage_mnemonic": stage_mnemonic,
        "metrics": {
            key: None if value is None else round(value, 4)
            for key, value in metrics.items()
            if key not in {"close", "change_pct", "bullish_ma", "bearish_ma", "breakout20"}
        },
        "checks": [
            {"name": "量比（当日量/前5日均量）", "value": None if volume_ratio is None else round(volume_ratio, 2)},
            {"name": "换手率相对20日均换手", "value": None if turnover_relative is None else round(turnover_relative, 2)},
            {"name": "均线多头排列", "passed": bullish_ma},
            {"name": "均线空头排列", "passed": bearish_ma},
            {"name": "突破前20日高点", "passed": breakout20},
            {"name": "过热过滤（乖离/换手/量能同时超标）", "passed": not overheat["overheated"], "detail": "；".join(overheat["hits"])},
        ],
        "signal": {
            "action": action,
            "title": signal_title,
            "detail": detail,
            "stage_name": stage_name,
        },
        "overheat": {
            "overheated": overheat["overheated"],
            "hits": overheat["hits"],
        },
        "suggested_quantity": suggested_quantity,
    }
