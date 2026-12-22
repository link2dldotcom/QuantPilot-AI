"""短线过热过滤：乖离、换手、量能同时过度放大时把买入信号降级为观察。"""

from __future__ import annotations

import pandas as pd

OVERHEAT_PREMIUM_MA20 = 0.16
OVERHEAT_TURNOVER_RELATIVE = 1.6
OVERHEAT_VOLUME_5_20 = 1.2


def volume_5_20_ratio(bars: pd.DataFrame | None) -> float | None:
    """最近 5 日均量相对最近 20 日均量的倍数。"""
    if bars is None or bars.empty or "volume" not in bars.columns:
        return None
    volume = pd.to_numeric(bars["volume"], errors="coerce").dropna()
    if len(volume) < 20:
        return None
    base = float(volume.iloc[-20:].mean())
    if base <= 0:
        return None
    return float(volume.iloc[-5:].mean() / base)


def evaluate_overheat(
    *,
    premium_ma20: float | None,
    turnover_relative: float | None,
    volume_5_20: float | None,
) -> dict:
    """三个过热条件同时满足才算过热，任意一项缺失都不触发。"""
    hits: list[str] = []
    if premium_ma20 is not None and premium_ma20 > OVERHEAT_PREMIUM_MA20:
        hits.append(f"相对 MA20 乖离 {premium_ma20 * 100:.1f}%（阈值 {OVERHEAT_PREMIUM_MA20 * 100:.0f}%）")
    if turnover_relative is not None and turnover_relative > OVERHEAT_TURNOVER_RELATIVE:
        hits.append(f"换手 {turnover_relative:.2f} 倍 20 日均换手（阈值 {OVERHEAT_TURNOVER_RELATIVE:g} 倍）")
    if volume_5_20 is not None and volume_5_20 > OVERHEAT_VOLUME_5_20:
        hits.append(f"5 日均量 {volume_5_20:.2f} 倍 20 日均量（阈值 {OVERHEAT_VOLUME_5_20:g} 倍）")
    return {
        "overheated": len(hits) == 3,
        "hits": hits,
        "premium_ma20": premium_ma20,
        "turnover_relative": turnover_relative,
        "volume_5_20": volume_5_20,
    }


def evaluate_overheat_from_bars(bars: pd.DataFrame | None) -> dict:
    """从日线直接计算三个过热指标。"""
    if bars is None or bars.empty or "close" not in bars.columns:
        return evaluate_overheat(
            premium_ma20=None, turnover_relative=None, volume_5_20=None
        )
    close = pd.to_numeric(bars["close"], errors="coerce")
    premium_ma20 = None
    if len(close) >= 20:
        base = float(close.iloc[-20:].mean())
        if base > 0:
            premium_ma20 = float(close.iloc[-1]) / base - 1
    turnover_relative = None
    if "turnover_rate" in bars.columns:
        turnover = pd.to_numeric(bars["turnover_rate"], errors="coerce").dropna()
        if len(turnover) >= 20:
            base = float(turnover.iloc[-20:].mean())
            if base > 0:
                turnover_relative = float(turnover.iloc[-1]) / base
    return evaluate_overheat(
        premium_ma20=premium_ma20,
        turnover_relative=turnover_relative,
        volume_5_20=volume_5_20_ratio(bars),
    )
