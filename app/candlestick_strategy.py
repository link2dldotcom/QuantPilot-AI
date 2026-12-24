"""K线形态口诀策略.

将《总结K线形态口诀》中的单根、双根、三根K线组合，以及经典价格形态
转成可计算的规则，并用 100 分六因子体系给出当日操作参考：

    形态 20 / 趋势均线 20 / 量能 20 / 支撑压力 15 / 动能 15 / 多周期 10

所有判断只使用当日及之前已完成的日线数据，避免未来函数。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.long_term_strategy import (
    LOT_SIZE,
    _annualised,
    _attach_timeframe_trend,
    _close_trade,
    _max_drawdown,
    _profit_factor,
    _resample_ohlcv,
    _trend_frame,
    _trend_summary,
    _win_rate,
    add_long_term_indicators,
    calculate_position,
    detect_confirmed_pivots,
    detect_patterns,
)

from app.overheat import evaluate_overheat_from_bars

STRATEGY_NAME = "candlestick_pattern"
MIN_DAILY_BARS = 120
WARMUP_BARS = 60
CHART_BARS = 120
PRICE_PATTERN_LOOKBACK = 120
HOT_TURNOVER_PCT = 25.0
HOT_TURNOVER_RELATIVE = 2.0

PRICE_MNEMONICS: dict[str, str] = {
    "W底": "双底不破前低，放量突破颈线",
    "头肩底": "左肩右肩护着头，放量突破颈线走",
    "圆弧底": "底部磨得久，上涨走得稳",
    "杯柄": "杯身筑底柄洗盘，突破杯沿再上车",
    "M头": "双顶不过前高，跌破颈线离场",
    "头肩顶": "头高肩低颈线破，趋势转弱要减仓",
    "上升三角形": "高点横着走，低点步步高",
    "下降三角形": "低点守不住，高点步步低",
    "对称三角形": "高点下移低点升，等待突破定输赢",
    "旗形": "旗杆先发力，旗面来整理",
    "箱体整理": "箱底看支撑，箱顶看压力",
    "上升楔形": "上升楔形防下跌，量价背离要小心",
    "下降楔形": "下降楔形找反弹，突破上沿再确认",
}

STRONG_BEARISH = {
    "看跌吞没",
    "乌云盖顶",
    "黄昏之星",
    "三只乌鸦",
    "射击之星",
    "上吊线",
    "下降三法",
}


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def add_candlestick_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """在通用指标基础上补充 K 线实体、影线与区间位置。"""
    data = add_long_term_indicators(bars)
    open_ = data["open"]
    close = data["close"]
    high = data["high"]
    low = data["low"]

    body = (close - open_).abs()
    candle_range = (high - low).replace(0, np.nan)
    data["body"] = body
    data["body_ratio"] = (body / candle_range).clip(upper=1.0)
    data["upper_shadow"] = high - pd.concat([close, open_], axis=1).max(axis=1)
    data["lower_shadow"] = pd.concat([close, open_], axis=1).min(axis=1) - low
    data["is_bull"] = close >= open_

    data["high_60"] = high.rolling(60, min_periods=20).max()
    data["low_60"] = low.rolling(60, min_periods=20).min()
    span = (data["high_60"] - data["low_60"]).replace(0, np.nan)
    data["range_pos_60"] = ((close - data["low_60"]) / span).clip(0, 1)
    data["prev_close"] = close.shift(1)
    data["return_5d"] = close.pct_change(5, fill_method=None) * 100
    return data


# ---------------------------------------------------------------------------
# Pattern detection
# ---------------------------------------------------------------------------
def _pattern(
    name: str,
    direction: str,
    mnemonic: str,
    trade_date: str,
    detail: str,
    *,
    strength: int = 2,
    kind: str = "candle",
    active: bool = True,
    neckline: float | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "direction": direction,
        "mnemonic": mnemonic,
        "trade_date": trade_date,
        "confirmed_at": trade_date,
        "detail": detail,
        "strength": strength,
        "kind": kind,
        "active": active,
        "neckline": neckline,
        "status": "watch",
        "confirmed_at": None,
        "invalid_at": None,
        "invalid_reason": None,
    }


def detect_candle_patterns(data: pd.DataFrame, index: int | None = None) -> list[dict[str, Any]]:
    """识别截至 index 的最后一根K线所构成的形态口诀。"""
    if data.empty:
        return []
    if index is None:
        index = len(data) - 1
    if index < 1:
        return []

    row = data.iloc[index]
    prev = data.iloc[index - 1]
    trade_date = pd.Timestamp(row["trade_date"]).date().isoformat()

    open_ = _num(row.get("open"))
    close = _num(row.get("close"))
    high = _num(row.get("high"))
    low = _num(row.get("low"))
    if None in (open_, close, high, low):
        return []

    body = abs(close - open_)
    candle_range = max(high - low, 1e-9)
    upper = high - max(open_, close)
    lower = min(open_, close) - low
    bullish = close >= open_
    body_ratio = body / candle_range
    change_pct = body / close * 100 if close else 0.0
    position = _num(row.get("range_pos_60"))
    volume_ratio = _num(row.get("volume_ratio")) or 0.0
    rsi = _num(row.get("rsi14"))

    prev_open = _num(prev.get("open"))
    prev_close = _num(prev.get("close"))
    prev_high = _num(prev.get("high"))
    prev_low = _num(prev.get("low"))
    prev_body = abs((prev_close or 0) - (prev_open or 0))
    prev_bullish = (prev_close or 0) >= (prev_open or 0)

    patterns: list[dict[str, Any]] = []

    # ---- 单根K线 --------------------------------------------------------
    if body_ratio >= 0.7 and change_pct >= 2.5:
        if bullish:
            patterns.append(_pattern(
                "大阳线", "bullish", "阳线实体越长，多头力量越强",
                trade_date, f"实体占振幅 {body_ratio:.0%}，涨幅 {change_pct:.1f}%", strength=1,
            ))
        else:
            patterns.append(_pattern(
                "大阴线", "bearish", "长阴破位，趋势转弱",
                trade_date, f"实体占振幅 {body_ratio:.0%}，跌幅 {change_pct:.1f}%", strength=1,
            ))

    if lower >= 2 * body and upper <= max(body * 0.8, 1e-9) and body_ratio <= 0.4:
        if position is not None and position >= 0.6:
            patterns.append(_pattern(
                "上吊线", "bearish", "低位是锤头，高位是吊人",
                trade_date, "高位长下影，警惕多头力竭", strength=2,
            ))
        else:
            patterns.append(_pattern(
                "锤子线", "bullish", "低位长下影，空头打不动",
                trade_date, "下影线明显长于实体，下方承接较强", strength=2,
            ))

    if upper >= 2 * body and lower <= max(body * 0.8, 1e-9) and body_ratio <= 0.4:
        if position is not None and position >= 0.6:
            patterns.append(_pattern(
                "射击之星", "bearish", "高位长上影，冲高要回落",
                trade_date, "上影线远长于实体，上方抛压明显", strength=2,
            ))
        else:
            patterns.append(_pattern(
                "倒锤子线", "bullish", "低位倒锤头，试探上攻",
                trade_date, "低位长上影，多头开始试探", strength=1,
            ))

    if body_ratio <= 0.1 and candle_range > 0:
        patterns.append(_pattern(
            "十字星", "neutral", "十字星，变盘信号",
            trade_date, "开收几乎相同，多空暂时平衡", strength=1,
        ))
    elif body_ratio <= 0.3 and upper >= body and lower >= body:
        patterns.append(_pattern(
            "纺锤线", "neutral", "纺锤线，多空拉锯",
            trade_date, "上下影线均较长，方向待确认", strength=1,
        ))

    # ---- 双根K线 --------------------------------------------------------
    if prev_open is not None and prev_close is not None:
        if not prev_bullish and bullish and open_ <= prev_close and close >= prev_open and body >= prev_body * 1.05:
            patterns.append(_pattern(
                "看涨吞没", "bullish", "阳包阴，底部起",
                trade_date, "阳线完全吞没前一根阴线实体", strength=2,
            ))
        if prev_bullish and not bullish and open_ >= prev_close and close <= prev_open and body >= prev_body * 1.05:
            patterns.append(_pattern(
                "看跌吞没", "bearish", "阴包阳，顶部现",
                trade_date, "阴线完全吞没前一根阳线实体", strength=2,
            ))

        inside = max(open_, close) <= max(prev_open, prev_close) and min(open_, close) >= min(prev_open, prev_close)
        if inside and body < prev_body:
            if not prev_bullish:
                patterns.append(_pattern(
                    "看涨孕线", "bullish", "大阴孕小阳，跌势在减速",
                    trade_date, "小实体被前一根阴线包含", strength=1,
                ))
            elif prev_bullish:
                patterns.append(_pattern(
                    "看跌孕线", "bearish", "大阳孕小阴，涨势在减速",
                    trade_date, "小实体被前一根阳线包含", strength=1,
                ))

        prev_mid = (prev_open + prev_close) / 2
        if not prev_bullish and bullish and open_ < prev_close and prev_mid < close < prev_open:
            patterns.append(_pattern(
                "刺透形态", "bullish", "阴后阳，收复半实体",
                trade_date, "阳线深入前阴线实体一半以上", strength=2,
            ))
        if prev_bullish and not bullish and open_ > prev_close and prev_open < close < prev_mid:
            patterns.append(_pattern(
                "乌云盖顶", "bearish", "阳后阴，乌云盖顶要小心",
                trade_date, "阴线吞入前阳线实体一半以上", strength=2,
            ))

        if prev_low is not None and abs(low - prev_low) / max(prev_low, 1e-9) <= 0.003 and bullish:
            patterns.append(_pattern(
                "镊子底", "bullish", "两根探底，低点相近",
                trade_date, "连续两根K线最低价几乎相同", strength=1,
            ))
        if prev_high is not None and abs(high - prev_high) / max(prev_high, 1e-9) <= 0.003 and not bullish:
            patterns.append(_pattern(
                "镊子顶", "bearish", "两根探顶，高点相近",
                trade_date, "连续两根K线最高价几乎相同", strength=1,
            ))

    # ---- 三根K线 --------------------------------------------------------
    if index >= 2:
        second = data.iloc[index - 2]
        s_open = _num(second.get("open"))
        s_close = _num(second.get("close"))
        s_high = _num(second.get("high"))
        s_low = _num(second.get("low"))
        s_body_ratio = _num(second.get("body_ratio"))
        if None not in (s_open, s_close, s_high, s_low) and s_body_ratio is not None:
            s_bullish = s_close >= s_open
            s_mid = (s_open + s_close) / 2
            s_body = abs(s_close - s_open)
            if (
                not s_bullish
                and s_body_ratio >= 0.4
                and body_ratio <= 0.35
                and bullish
                and close > s_mid
            ):
                patterns.append(_pattern(
                    "早晨之星", "bullish", "黑夜之后见晨星，反转向上",
                    trade_date, "大阴线后小星线企稳，阳线收复过半", strength=3,
                ))
            if (
                s_bullish
                and s_body_ratio >= 0.4
                and body_ratio <= 0.35
                and not bullish
                and close < s_mid
            ):
                patterns.append(_pattern(
                    "黄昏之星", "bearish", "黄昏之星现，涨势要休息",
                    trade_date, "大阳线后小星线滞涨，阴线跌破过半", strength=3,
                ))

    if index >= 2:
        last_three = data.iloc[index - 2: index + 1]
        if (
            all(bool(value) for value in last_three["is_bull"].tolist())
            and last_three["close"].is_monotonic_increasing
            and (last_three["body_ratio"] >= 0.4).all()
        ):
            patterns.append(_pattern(
                "红三兵", "bullish", "三阳开泰步步高",
                trade_date, "连续三根阳线且收盘逐日抬高", strength=2,
            ))
        if (
            not any(bool(value) for value in last_three["is_bull"].tolist())
            and last_three["close"].is_monotonic_decreasing
            and (last_three["body_ratio"] >= 0.4).all()
        ):
            patterns.append(_pattern(
                "三只乌鸦", "bearish", "三只乌鸦枝头叫，跌势还没完",
                trade_date, "连续三根阴线且收盘逐日走低", strength=2,
            ))

    if index >= 4:
        first = data.iloc[index - 4]
        f_open = _num(first.get("open"))
        f_close = _num(first.get("close"))
        f_body_ratio = _num(first.get("body_ratio"))
        if None not in (f_open, f_close) and f_body_ratio is not None:
            f_bullish = f_close >= f_open
            f_body = abs(f_close - f_open)
            middle = data.iloc[index - 3: index]
            contained = bool(
                ((middle["body"] <= f_body * 0.7)
                 & (middle["low"] >= min(f_open, f_close) - f_body * 0.5)
                 & (middle["high"] <= max(f_open, f_close) + f_body * 0.5)).all()
            )
            if f_bullish and f_body_ratio >= 0.5 and contained and bullish and close > f_close:
                patterns.append(_pattern(
                    "上升三法", "bullish", "大阳之后小整理，再阳确认续涨",
                    trade_date, "大阳线后三根小K线不破位，再收阳突破", strength=3,
                ))
            if (not f_bullish) and f_body_ratio >= 0.5 and contained and not bullish and close < f_close:
                patterns.append(_pattern(
                    "下降三法", "bearish", "大阴之后小反抽，再阴确认续跌",
                    trade_date, "大阴线后三根小K线不越位，再收阴破位", strength=3,
                ))

    # ---- 缺口 ----------------------------------------------------------
    if prev_high is not None and low > prev_high:
        if (position is not None and position >= 0.85) or (rsi is not None and rsi >= 75):
            patterns.append(_pattern(
                "衰竭缺口", "bearish", "末端跳空，警惕强弩之末",
                trade_date, "高位向上跳空且涨幅已大，注意回补", strength=1,
            ))
        else:
            gap_type = "突破缺口" if volume_ratio >= 1.5 else "向上跳空"
            patterns.append(_pattern(
                gap_type, "bullish", "跳空不补，趋势偏强",
                trade_date, f"今日最低价高于昨日最高价，量比 {volume_ratio:.2f}", strength=2,
            ))
    if prev_low is not None and high < prev_low:
        gap_type = "向下跳空" if volume_ratio < 1.5 else "向下突破缺口"
        patterns.append(_pattern(
            gap_type, "bearish", "跳空低开不补，趋势偏弱",
            trade_date, f"今日最高价低于昨日最低价，量比 {volume_ratio:.2f}", strength=2,
        ))

    return _apply_pattern_lifecycle(data, index, patterns)


def _apply_pattern_lifecycle(
    data: pd.DataFrame,
    signal_index: int,
    patterns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """为单K/组合形态标记观察、确认和失效状态，不读取未来日线。"""
    if signal_index >= len(data) - 1:
        return patterns
    base = data.iloc[signal_index]
    base_close = _num(base.get("close"))
    base_low = _num(base.get("low"))
    base_high = _num(base.get("high"))
    if base_close is None:
        return patterns

    window = data.iloc[signal_index + 1:signal_index + 4]
    for pattern in patterns:
        direction = pattern["direction"]
        confirmed = False
        invalid_at = None
        invalid_reason = None
        for _, follow in window.iterrows():
            close = _num(follow.get("close"))
            low = _num(follow.get("low"))
            high = _num(follow.get("high"))
            follow_date = pd.Timestamp(follow["trade_date"]).date().isoformat()
            if close is None:
                continue
            if direction == "bullish":
                if close > base_close:
                    confirmed = True
                    pattern["confirmed_at"] = follow_date
                    break
                if base_low is not None and low is not None and low < base_low:
                    invalid_at = follow_date
                    invalid_reason = "后续收盘或最低价跌破形态低点"
                    break
            elif direction == "bearish":
                if close < base_close:
                    confirmed = True
                    pattern["confirmed_at"] = follow_date
                    break
                if base_high is not None and high is not None and high > base_high:
                    invalid_at = follow_date
                    invalid_reason = "后续最高价突破形态高点"
                    break
        if confirmed:
            pattern["status"] = "confirmed"
            pattern["active"] = True
        elif invalid_at:
            pattern["status"] = "invalid"
            pattern["active"] = False
            pattern["invalid_at"] = invalid_at
            pattern["invalid_reason"] = invalid_reason
        else:
            pattern["status"] = "watch"
            pattern["active"] = True
    return patterns


def detect_price_patterns(data: pd.DataFrame) -> list[dict[str, Any]]:
    """复用中长期模块的经典价格形态，并补充口诀。"""
    if data.empty:
        return []
    pivots = detect_confirmed_pivots(data)
    found: list[dict[str, Any]] = []
    for raw in detect_patterns(data, pivots):
        name = str(raw["name"])
        confirmed = pd.Timestamp(raw["confirmed_at"]).date().isoformat()
        found.append(_pattern(
            name,
            str(raw["direction"]),
            PRICE_MNEMONICS.get(name, ""),
            confirmed,
            str(raw["detail"]),
            strength=3 if raw.get("active") else 1,
            kind="price",
            active=bool(raw.get("active")),
            neckline=_num(raw.get("neckline")),
        ))
    return found


def detect_patterns_for_analysis(data: pd.DataFrame) -> list[dict[str, Any]]:
    candle_patterns = []
    start = max(1, len(data) - 20)
    for index in range(start, len(data)):
        candle_patterns.extend(detect_candle_patterns(data, index))
    patterns = candle_patterns + detect_price_patterns(data)
    deduped: dict[str, dict[str, Any]] = {}
    for pattern in patterns:
        key = pattern["name"]
        existing = deduped.get(key)
        if (
            existing is None
            or pattern["strength"] > existing["strength"]
            or (
                pattern["strength"] == existing["strength"]
                and pattern["trade_date"] >= existing["trade_date"]
            )
        ):
            deduped[key] = pattern
    return list(deduped.values())


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_factors(
    row: pd.Series,
    patterns: list[dict[str, Any]],
    trends: dict[str, dict[str, Any]],
) -> dict[str, float]:
    close = _num(row.get("close")) or 0.0
    ma5 = _num(row.get("ma5"))
    ma10 = _num(row.get("ma10"))
    ma20 = _num(row.get("ma20"))
    ma60 = _num(row.get("ma60"))
    prev_close = _num(row.get("prev_close"))

    # 1) 形态 20 分
    pattern_score = 0.0
    for pattern in patterns:
        if pattern.get("status") == "invalid":
            continue
        if pattern["kind"] == "price":
            if not pattern["active"]:
                continue
            pattern_score += 10 if pattern["direction"] == "bullish" else -10
        elif pattern["direction"] == "bullish":
            pattern_score += 8 if pattern["strength"] >= 2 else 4
        elif pattern["direction"] == "bearish":
            pattern_score -= 8 if pattern["strength"] >= 2 else 4
    pattern_score = _clamp(pattern_score, 0, 20)

    # 2) 趋势均线 20 分
    trend_score = 0.0
    if ma5 is not None and close > ma5:
        trend_score += 4
    if ma5 is not None and ma10 is not None and ma5 > ma10:
        trend_score += 4
    if ma10 is not None and ma20 is not None and ma10 > ma20:
        trend_score += 4
    if ma20 is not None and ma60 is not None and ma20 > ma60:
        trend_score += 5
    if ma20 is not None and close > ma20:
        trend_score += 3
    trend_score = _clamp(trend_score, 0, 20)

    # 3) 量能 20 分
    volume_score = 0.0
    volume_ratio = _num(row.get("volume_ratio")) or 0.0
    vma5 = _num(row.get("volume_ma5"))
    vma20 = _num(row.get("volume_ma20"))
    rising = prev_close is not None and close > prev_close
    if rising and volume_ratio >= 1.5:
        volume_score += 8
    elif rising and volume_ratio >= 1.0:
        volume_score += 5
    elif not rising and volume_ratio < 0.8:
        volume_score += 4
    if vma5 is not None and vma20 is not None and vma5 > vma20:
        volume_score += 4
        if ma20 is not None and close > ma20:
            volume_score += 4
    if ma60 is not None and close > ma60:
        volume_score += 4
    volume_score = _clamp(volume_score, 0, 20)

    # 4) 支撑压力 15 分
    support_score = 0.0
    position = _num(row.get("range_pos_60"))
    if position is not None:
        if position <= 0.25:
            support_score += 7
        elif position <= 0.75:
            support_score += 6
        else:
            support_score += 3
        if position <= 0.15:
            support_score += 4
    if ma60 is not None and close > ma60:
        support_score += 4
    support_score = _clamp(support_score, 0, 15)

    # 5) 动能 15 分
    momentum_score = 0.0
    hist = _num(row.get("macd_hist"))
    dif = _num(row.get("macd_dif"))
    dea = _num(row.get("macd_dea"))
    rsi = _num(row.get("rsi14"))
    return_5d = _num(row.get("return_5d"))
    if hist is not None and hist > 0:
        momentum_score += 5
    if dif is not None and dea is not None and dif > dea:
        momentum_score += 4
    if rsi is not None:
        if 45 <= rsi <= 70:
            momentum_score += 4
        elif 35 <= rsi < 45 or 70 < rsi <= 80:
            momentum_score += 2
    if return_5d is not None and return_5d > 0:
        momentum_score += 2
    momentum_score = _clamp(momentum_score, 0, 15)

    # 6) 多周期 10 分
    multi_score = 0.0
    for key, weight in (("monthly", 4), ("weekly", 4), ("daily", 2)):
        if (trends.get(key) or {}).get("trend") == "up":
            multi_score += weight

    total = round(
        pattern_score + trend_score + volume_score + support_score + momentum_score + multi_score,
        1,
    )
    return {
        "pattern": round(pattern_score, 1),
        "trend": round(trend_score, 1),
        "volume": round(volume_score, 1),
        "support": round(support_score, 1),
        "momentum": round(momentum_score, 1),
        "multi_timeframe": round(multi_score, 1),
        "total": total,
    }


def _breaks_out(
    pattern: dict[str, Any],
    close: float,
    prior_high_5: float | None,
) -> bool:
    """形态是否已完成突破：价格形态看颈线，K线口诀看近5日高点。"""
    neckline = _num(pattern.get("neckline"))
    if neckline is not None and neckline > 0:
        return close >= neckline
    if prior_high_5 is None or prior_high_5 <= 0:
        return False
    return close >= prior_high_5


def derive_signal(
    factors: dict[str, float],
    patterns: list[dict[str, Any]],
    trends: dict[str, dict[str, Any]],
    row: pd.Series,
    *,
    entry_score: float = 60,
    exit_score: float = 45,
    prior_high_5: float | None = None,
    overheat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bullish = [
        pattern for pattern in patterns
        if pattern["direction"] == "bullish" and pattern["strength"] >= 2
        and pattern.get("status") != "invalid"
    ]
    bearish = [
        pattern for pattern in patterns
        if pattern["direction"] == "bearish"
        and (pattern["kind"] == "price" and pattern["active"] or pattern["name"] in STRONG_BEARISH)
    ]
    up_timeframes = sum(
        1 for key in ("monthly", "weekly", "daily")
        if (trends.get(key) or {}).get("trend") == "up"
    )
    close = _num(row.get("close")) or 0.0
    ma60 = _num(row.get("ma60"))
    daily_trend = (trends.get("daily") or {}).get("trend")
    # 形态触发前置：强度≥2的看涨形态 + 收盘站上颈线（价格形态）或近5日高点（K线口诀）
    triggered = [
        pattern for pattern in bullish
        if _breaks_out(pattern, close, prior_high_5)
    ]

    if bearish or factors["total"] < exit_score or (
        daily_trend == "down" and ma60 is not None and close < ma60
    ):
        action = "exit"
        title = "退出观察"
        detail = "出现看跌形态或评分走弱，优先控制回撤。"
    elif triggered or (factors["total"] >= entry_score and bullish):
        action = "buy_watch"
        title = "买入观察"
        names = "、".join(pattern["name"] for pattern in (triggered or bullish))
        if triggered:
            detail = (
                f"出现强度≥2的看涨形态（{names}）且收盘站上颈线/近5日高点，"
                f"按形态突破规则前置买入观察；当前总分 {factors['total']:.0f}"
                f"（{'达到' if factors['total'] >= entry_score else '未达'} {entry_score:.0f} 入门线）。"
            )
        else:
            detail = (
                f"看涨形态（{names}）叠加总分 {factors['total']:.0f} 达到 {entry_score:.0f} 入门线，"
                "列为买入观察，等待突破或回踩确认后介入。"
            )
        if up_timeframes == 0:
            detail += " 当前月/周/日周期趋势均未向上，按形态优先规则不再等待周期确认。"
        turnover = _num(row.get("turnover_rate"))
        turnover_relative = None if not overheat else overheat.get("turnover_relative")
        if overheat and overheat.get("overheated"):
            action = "hold"
            title = "过热降温，观察不买入"
            detail += " 过热过滤：" + "；".join(overheat["hits"]) + "，短线透支，降级为观察不买入。"
        elif (
            turnover is not None
            and turnover > HOT_TURNOVER_PCT
            and turnover_relative is not None
            and turnover_relative > HOT_TURNOVER_RELATIVE
        ):
            action = "hold"
            title = "高换手追涨，建议等回踩"
            pieces = []
            if turnover is not None:
                pieces.append(f"当日换手 {turnover:.1f}%")
            if turnover_relative is not None:
                pieces.append(f"相对 20 日均换手 {turnover_relative:.2f} 倍")
            detail += (
                f" 换手风险提示：{'、'.join(pieces)}，短线筹码交换过快，"
                "按规则降级为观察，建议等回踩缩量再介入。"
            )
    else:
        action = "hold"
        title = "持有观察"
        detail = "看涨形态未突破颈线/近5日高点，且总分未达入门线，继续跟踪。"

    return {
        "action": action,
        "title": title,
        "detail": detail,
        "total_score": factors["total"],
        "up_timeframes": up_timeframes,
        "bullish_patterns": [pattern["name"] for pattern in bullish],
        "bearish_patterns": [pattern["name"] for pattern in bearish],
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def _serialise_pattern(pattern: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": pattern["name"],
        "direction": pattern["direction"],
        "kind": pattern["kind"],
        "mnemonic": pattern["mnemonic"],
        "detail": pattern["detail"],
        "strength": pattern["strength"],
        "trade_date": pattern["trade_date"],
        "confirmed_at": pattern["confirmed_at"],
        "active": pattern["active"],
        "neckline": None if pattern["neckline"] is None else round(pattern["neckline"], 3),
        "status": pattern.get("status", "watch"),
        "confirmed_at": pattern.get("confirmed_at"),
        "invalid_at": pattern.get("invalid_at"),
        "invalid_reason": pattern.get("invalid_reason"),
    }


def _serialise_chart(data: pd.DataFrame, bars: int = CHART_BARS) -> list[dict[str, Any]]:
    """输出K线所需 OHLC，前端可直接绘制日K与颈线。"""
    return [
        {
            "trade_date": pd.Timestamp(row.trade_date).date().isoformat(),
            "open": round(float(row.open), 3),
            "high": round(float(row.high), 3),
            "low": round(float(row.low), 3),
            "close": round(float(row.close), 3),
            "volume": round(float(row.volume), 0),
        }
        for row in data.tail(bars).itertuples()
    ]


def _trends_for(data: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    daily_frame = data.set_index("trade_date")[["open", "high", "low", "close", "volume"]]
    weekly = _resample_ohlcv(data, "W-FRI")
    monthly = _resample_ohlcv(data, "ME")
    monthly_trend = _trend_frame(monthly, 3, 6, 3) if len(monthly) else monthly
    weekly_trend = _trend_frame(weekly, 5, 20, 5) if len(weekly) else weekly
    daily_trend = _trend_frame(daily_frame, 5, 20, 5)
    trends = {
        "monthly": _trend_summary(monthly_trend, "monthly", 6),
        "weekly": _trend_summary(weekly_trend, "weekly", 20),
        "daily": _trend_summary(daily_trend, "daily", 20),
    }
    return trends, {"monthly": monthly_trend, "weekly": weekly_trend, "daily": daily_trend}


def analyze_candlestick(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    risk_pct: float = 0.01,
    atr_multiple: float = 2.0,
    max_position_pct: float = 0.30,
) -> dict[str, Any]:
    data = add_candlestick_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(
            f"K线形态策略至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根"
        )

    trends, _ = _trends_for(data)
    patterns = detect_patterns_for_analysis(data)
    last = data.iloc[-1]
    factors = score_factors(last, patterns, trends)
    recent_highs = data["high"].iloc[max(0, len(data) - 6):len(data) - 1]
    prior_high_5 = float(recent_highs.max()) if len(recent_highs) else None
    signal = derive_signal(
        factors, patterns, trends, last,
        prior_high_5=prior_high_5,
        overheat=evaluate_overheat_from_bars(bars),
    )
    position = calculate_position(
        data,
        initial_capital,
        risk_pct=risk_pct,
        atr_multiple=atr_multiple,
        max_position_pct=max_position_pct,
    )

    indicators = {
        "close": _num(last.get("close")),
        "ma5": _num(last.get("ma5")),
        "ma10": _num(last.get("ma10")),
        "ma20": _num(last.get("ma20")),
        "ma60": _num(last.get("ma60")),
        "rsi14": _num(last.get("rsi14")),
        "macd_dif": _num(last.get("macd_dif")),
        "macd_dea": _num(last.get("macd_dea")),
        "macd_hist": _num(last.get("macd_hist")),
        "atr14": _num(last.get("atr14")),
        "volume_ratio": _num(last.get("volume_ratio")),
        "range_pos_60": _num(last.get("range_pos_60")),
    }
    indicators = {
        key: None if value is None else round(value, 3)
        for key, value in indicators.items()
    }

    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "as_of_date": pd.Timestamp(last["trade_date"]).date().isoformat(),
        "bar_count": len(data),
        "indicators": indicators,
        "trends": trends,
        "patterns": [_serialise_pattern(pattern) for pattern in patterns],
        "factor_scores": factors,
        "total_score": factors["total"],
        "signal": signal,
        "position": position,
        "chart": _serialise_chart(data),
    }


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def backtest_candlestick(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    entry_score: float = 60,
    exit_score: float = 45,
    risk_pct: float = 0.01,
    atr_multiple: float = 2.0,
    max_position_pct: float = 0.30,
    cost_rate: float = 0.001,
) -> dict[str, Any]:
    data = add_candlestick_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(
            f"K线形态策略至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根"
        )

    _, trend_frames = _trends_for(data)
    merged = data
    for prefix in ("monthly", "weekly", "daily"):
        merged = _attach_timeframe_trend(merged, trend_frames[prefix], prefix)

    cash = float(initial_capital)
    quantity = 0
    entry: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []

    for index in range(len(merged)):
        row = merged.iloc[index]
        trade_date = pd.Timestamp(row["trade_date"])
        open_price = float(row["open"])
        high_price = float(row["high"])
        low_price = float(row["low"])
        close_price = float(row["close"])

        if pending is not None:
            if pending["side"] == "sell" and index > 0:
                proceeds = open_price * quantity * (1 - cost_rate)
                cash += proceeds
                if entry is not None:
                    trades.append(
                        _close_trade(entry, trade_date, open_price, quantity, pending["reason"], cost_rate)
                    )
                quantity = 0
                entry = None
            elif pending["side"] == "buy" and quantity == 0:
                budget = min(cash, pending["quantity"] * open_price * (1 + cost_rate))
                affordable = int(budget / (open_price * (1 + cost_rate)) // LOT_SIZE * LOT_SIZE)
                if affordable > 0:
                    cost = affordable * open_price * (1 + cost_rate)
                    cash -= cost
                    quantity = affordable
                    entry = {
                        "date": trade_date.date().isoformat(),
                        "price": open_price,
                        "stop": pending["stop_price"],
                    }
            pending = None

        if entry is not None and low_price <= entry["stop"] and index >= WARMUP_BARS:
            exit_price = min(open_price, entry["stop"])
            proceeds = exit_price * quantity * (1 - cost_rate)
            cash += proceeds
            trades.append(_close_trade(entry, trade_date, exit_price, quantity, "ATR止损", cost_rate))
            quantity = 0
            entry = None

        equity_curve.append(
            {"trade_date": trade_date.date().isoformat(), "equity": round(cash + quantity * close_price, 2)}
        )

        if index < WARMUP_BARS or index >= len(merged) - 1:
            continue

        trends = {
            "monthly": {"trend": row.get("monthly_trend")},
            "weekly": {"trend": row.get("weekly_trend")},
            "daily": {"trend": row.get("daily_trend")},
        }
        patterns = detect_candle_patterns(data.iloc[: index + 1].reset_index(drop=True), index)
        factors = score_factors(row, patterns, trends)
        prior_highs = data["high"].iloc[max(0, index - 5):index]
        signal = derive_signal(
            factors, patterns, trends, row,
            entry_score=entry_score, exit_score=exit_score,
            prior_high_5=float(prior_highs.max()) if len(prior_highs) else None,
            overheat=evaluate_overheat_from_bars(data.iloc[: index + 1]),
        )

        if quantity == 0 and signal["action"] == "buy_watch":
            position = calculate_position(
                data.iloc[: index + 1],
                cash,
                risk_pct=risk_pct,
                atr_multiple=atr_multiple,
                max_position_pct=max_position_pct,
            )
            if position["suggested_quantity"] > 0:
                pending = {
                    "side": "buy",
                    "quantity": position["suggested_quantity"],
                    "stop_price": position["stop_price"],
                }
        elif quantity > 0 and signal["action"] == "exit":
            pending = {"side": "sell", "reason": "口诀信号退出"}

    final_equity = equity_curve[-1]["equity"] if equity_curve else initial_capital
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
        "entry_score": entry_score,
        "exit_score": exit_score,
        "execution": "收盘按口诀评分生成信号，次日开盘成交；ATR 止损盘中触发",
        "trades": trades,
        "equity_curve": equity_curve,
    }
