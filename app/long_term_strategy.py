"""Medium/long-term multi-timeframe trend strategy.

The module is data-source agnostic: it accepts a normalised daily OHLCV frame
(from the local database or the CSV adapter) and returns plain dictionaries so
the FastAPI router and tests can share the same core logic.

Design notes
------------
* Weekly/monthly trends are resampled from daily bars.  Only *completed*
  periods are used, so the result never depends on the current, still-forming
  higher-timeframe candle.
* Pivots are fractal pivots that require ``right`` future bars to confirm.  The
  confirmation date is recorded as ``confirmed_at``; any consumer must filter
  pivots with ``confirmed_at <= as_of`` (see :func:`pivots_as_of`) to avoid
  look-ahead bias.
* The score is a 0-100 sum of six factors and is deliberately rule-based.
"""

from __future__ import annotations

import io
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

STRATEGY_NAME = "long_term_trend"
LOT_SIZE = 100
MIN_DAILY_BARS = 260
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
CHART_BARS = 120

REQUIRED_COLUMNS = ("trade_date", "open", "high", "low", "close", "volume")

CSV_ALIASES = {
    "trade_date": {"trade_date", "date", "日期", "交易日期", "时间"},
    "open": {"open", "开盘", "开盘价"},
    "high": {"high", "最高", "最高价"},
    "low": {"low", "最低", "最低价"},
    "close": {"close", "收盘", "收盘价"},
    "volume": {"volume", "vol", "成交量", "量"},
}
_ALIAS_LOOKUP = {
    alias.lower(): canonical
    for canonical, aliases in CSV_ALIASES.items()
    for alias in aliases
}


# ---------------------------------------------------------------------------
# Data preparation / CSV adapter
# ---------------------------------------------------------------------------
def _read_csv(source: Any) -> pd.DataFrame:
    if isinstance(source, (bytes, bytearray)):
        for encoding in ("utf-8-sig", "gbk", "utf-8"):
            try:
                return pd.read_csv(io.BytesIO(source), encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("CSV 编码无法识别，请使用 UTF-8 或 GBK")
    return pd.read_csv(source)


def load_bars_from_csv(source: Any) -> pd.DataFrame:
    """Load OHLCV bars from a CSV path, buffer, or raw bytes.

    Accepts English or common Chinese headers (日期/开盘/最高/最低/收盘/成交量).
    """
    frame = _read_csv(source)
    rename = {
        column: _ALIAS_LOOKUP[str(column).strip().lower()]
        for column in frame.columns
        if str(column).strip().lower() in _ALIAS_LOOKUP
    }
    return _prepare_bars(frame.rename(columns=rename))


def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in bars.columns]
    if missing:
        raise ValueError(f"行情数据缺少列: {missing}")
    keep = list(REQUIRED_COLUMNS) + [
        column for column in ("amount", "turnover_rate", "pct_change") if column in bars.columns
    ]
    data = bars.loc[:, keep].copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"], errors="coerce")
    for column in ("open", "high", "low", "close", "volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = (
        data.dropna(subset=list(REQUIRED_COLUMNS))
        .sort_values("trade_date")
        .drop_duplicates("trade_date", keep="last")
        .reset_index(drop=True)
    )
    if data.empty:
        raise ValueError("行情数据为空")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("行情价格必须为正数")
    if (data["high"] < data["low"]).any():
        raise ValueError("行情 high 不能小于 low")
    if (data["volume"] < 0).any():
        raise ValueError("成交量不能为负数")
    return data


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def add_long_term_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Add MA / ATR / RSI / MACD / volume indicators to a daily OHLCV frame."""
    data = _prepare_bars(bars)
    close = data["close"]
    high = data["high"]
    low = data["low"]

    for window in (5, 10, 20, 60):
        data[f"ma{window}"] = close.rolling(window, min_periods=window).mean()

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    data["atr_pct"] = data["atr14"] / close * 100

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    average_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    average_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    data["rsi14"] = 100 - 100 / (1 + relative_strength)
    data.loc[(average_loss == 0) & (average_gain > 0), "rsi14"] = 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["macd_dif"] = ema12 - ema26
    data["macd_dea"] = data["macd_dif"].ewm(span=9, adjust=False).mean()
    data["macd_hist"] = data["macd_dif"] - data["macd_dea"]

    data["volume_ma5"] = data["volume"].rolling(5, min_periods=5).mean()
    data["volume_ma20"] = data["volume"].rolling(20, min_periods=20).mean()
    data["volume_ratio"] = data["volume"] / data["volume_ma20"].replace(0, np.nan)
    data["return_20d"] = close.pct_change(20, fill_method=None) * 100
    data["return_60d"] = close.pct_change(60, fill_method=None) * 100
    data["drawdown_60d"] = (close / close.rolling(60, min_periods=20).max() - 1) * 100
    return data


# ---------------------------------------------------------------------------
# Multi-timeframe trend
# ---------------------------------------------------------------------------
def _resample_ohlcv(data: pd.DataFrame, rule: str) -> pd.DataFrame:
    frame = data.set_index("trade_date")[["open", "high", "low", "close", "volume"]]
    resampled = frame.resample(rule, label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    if not resampled.empty and resampled.index[-1] > frame.index[-1]:
        # Drop the still-forming period.
        resampled = resampled.iloc[:-1]
    return resampled


def _trend_frame(frame: pd.DataFrame, fast: int, slow: int, slope_window: int) -> pd.DataFrame:
    close = frame["close"]
    ma_fast = close.rolling(fast, min_periods=fast).mean()
    ma_slow = close.rolling(slow, min_periods=slow).mean()
    slope = ma_slow.pct_change(slope_window, fill_method=None) * 100
    trend = pd.Series("sideways", index=frame.index, dtype="object")
    trend.loc[(close > ma_fast) & (ma_fast > ma_slow) & (slope > 0)] = "up"
    trend.loc[(close < ma_fast) & (ma_fast < ma_slow) & (slope < 0)] = "down"
    return pd.DataFrame(
        {
            "trend": trend,
            "close": close,
            "ma_fast": ma_fast,
            "ma_slow": ma_slow,
            "slope_pct": slope,
        },
        index=frame.index,
    )


def _attach_timeframe_trend(
    daily: pd.DataFrame, trend_frame: pd.DataFrame, prefix: str
) -> pd.DataFrame:
    if trend_frame.empty:
        out = daily.copy()
        out[f"{prefix}_trend"] = "sideways"
        for column in ("close", "ma_fast", "ma_slow", "slope_pct"):
            out[f"{prefix}_{column}"] = np.nan
        return out
    right = pd.DataFrame(
        {
            "available_date": trend_frame.index,
            f"{prefix}_trend": trend_frame["trend"].to_numpy(),
            f"{prefix}_close": trend_frame["close"].to_numpy(),
            f"{prefix}_ma_fast": trend_frame["ma_fast"].to_numpy(),
            f"{prefix}_ma_slow": trend_frame["ma_slow"].to_numpy(),
            f"{prefix}_slope_pct": trend_frame["slope_pct"].to_numpy(),
        }
    )
    return pd.merge_asof(
        daily.sort_values("trade_date").reset_index(drop=True),
        right.sort_values("available_date"),
        left_on="trade_date",
        right_on="available_date",
        direction="backward",
    )


def _trend_summary(trend_frame: pd.DataFrame, label: str, slow: int) -> dict[str, Any]:
    if trend_frame.empty:
        return {
            "timeframe": label,
            "trend": "sideways",
            "available": False,
            "as_of": None,
            "close": None,
            "ma_fast": None,
            "ma_slow": None,
            "slope_pct": None,
        }
    last = trend_frame.iloc[-1]
    return {
        "timeframe": label,
        "trend": str(last["trend"]),
        "available": bool(len(trend_frame) >= slow),
        "as_of": trend_frame.index[-1].date().isoformat(),
        "close": _round(last["close"]),
        "ma_fast": _round(last["ma_fast"]),
        "ma_slow": _round(last["ma_slow"]),
        "slope_pct": _round(last["slope_pct"]),
    }


# ---------------------------------------------------------------------------
# Pivots
# ---------------------------------------------------------------------------
def detect_confirmed_pivots(
    data: pd.DataFrame, left: int = PIVOT_LEFT, right: int = PIVOT_RIGHT
) -> list[dict[str, Any]]:
    """Detect fractal pivots and record when each pivot becomes confirmed."""
    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    dates = pd.to_datetime(data["trade_date"]).to_numpy()
    pivots: list[dict[str, Any]] = []
    for index in range(left, len(data) - right):
        high_window = highs[index - left : index + right + 1]
        if highs[index] >= high_window.max() and (high_window < highs[index]).sum() == len(high_window) - 1:
            pivots.append(
                {
                    "kind": "high",
                    "price": float(highs[index]),
                    "pivot_index": index,
                    "confirmed_index": index + right,
                    "pivot_date": pd.Timestamp(dates[index]),
                    "confirmed_at": pd.Timestamp(dates[index + right]),
                }
            )
        low_window = lows[index - left : index + right + 1]
        if lows[index] <= low_window.min() and (low_window > lows[index]).sum() == len(low_window) - 1:
            pivots.append(
                {
                    "kind": "low",
                    "price": float(lows[index]),
                    "pivot_index": index,
                    "confirmed_index": index + right,
                    "pivot_date": pd.Timestamp(dates[index]),
                    "confirmed_at": pd.Timestamp(dates[index + right]),
                }
            )
    return sorted(pivots, key=lambda pivot: pivot["pivot_index"])


def pivots_as_of(pivots: Iterable[dict[str, Any]], as_of: Any) -> list[dict[str, Any]]:
    """Return only pivots already confirmed at ``as_of``."""
    cutoff = pd.Timestamp(as_of)
    return [pivot for pivot in pivots if pivot["confirmed_at"] <= cutoff]


# ---------------------------------------------------------------------------
# Pattern recognition
# ---------------------------------------------------------------------------
def _similar(left: float, right: float, tolerance: float) -> bool:
    base = max(abs(left), abs(right), 1e-9)
    return abs(left - right) / base <= tolerance


def _last_of(pivots: Iterable[dict[str, Any]], kind: str, count: int) -> list[dict[str, Any]]:
    selected = [pivot for pivot in pivots if pivot["kind"] == kind]
    return selected[-count:]


def _between(
    pivots: Iterable[dict[str, Any]], kind: str, start_index: int, end_index: int
) -> list[dict[str, Any]]:
    return [
        pivot
        for pivot in pivots
        if pivot["kind"] == kind and start_index < pivot["pivot_index"] < end_index
    ]


def _pivot_point(pivot: dict[str, Any]) -> dict[str, Any]:
    return {
        "trade_date": pivot["pivot_date"],
        "price": round(float(pivot["price"]), 3),
    }


def _bar_point(data: pd.DataFrame, index: int) -> dict[str, Any]:
    row = data.iloc[index]
    return {
        "trade_date": pd.Timestamp(row["trade_date"]),
        "price": round(float(row["close"]), 3),
    }


def _sample_bar_points(
    data: pd.DataFrame, start: int, end: int, count: int = 10
) -> list[dict[str, Any]]:
    """Sample closes between two bar indices so the UI can sketch a curve."""
    start = max(0, min(start, len(data) - 1))
    end = max(start, min(end, len(data) - 1))
    span = end - start
    if span == 0:
        return [_bar_point(data, start)]
    step = max(1, span // max(1, count - 1))
    indices = list(range(start, end, step))
    if indices[-1] != end:
        indices.append(end)
    return [_bar_point(data, index) for index in indices]


def _detect_w_bottom(
    pivots: list[dict[str, Any]], close: float, tolerance: float = 0.06
) -> dict[str, Any] | None:
    lows = _last_of(pivots, "low", 2)
    if len(lows) < 2:
        return None
    first, second = lows
    if second["pivot_index"] <= first["pivot_index"] or not _similar(first["price"], second["price"], tolerance):
        return None
    between = _between(pivots, "high", first["pivot_index"], second["pivot_index"])
    if not between:
        return None
    neckline = max(between, key=lambda pivot: pivot["price"])
    base = min(first["price"], second["price"])
    if (neckline["price"] - base) / base < 0.03:
        return None
    return {
        "name": "W底",
        "direction": "bullish",
        "confirmed_at": max(second["confirmed_at"], neckline["confirmed_at"]),
        "active": close > neckline["price"],
        "neckline": round(neckline["price"], 3),
        "detail": f"双底 {first['price']:.2f} / {second['price']:.2f}，颈线 {neckline['price']:.2f}",
        "points": sorted(
            [
                _pivot_point(first),
                _pivot_point(neckline),
                _pivot_point(second),
            ],
            key=lambda item: item["trade_date"],
        ),
    }


def _detect_head_shoulders_bottom(
    pivots: list[dict[str, Any]], close: float, tolerance: float = 0.08
) -> dict[str, Any] | None:
    lows = _last_of(pivots, "low", 3)
    if len(lows) < 3:
        return None
    left, head, right = lows
    if not (head["price"] < left["price"] and head["price"] < right["price"]):
        return None
    if not _similar(left["price"], right["price"], tolerance):
        return None
    left_neck = _between(pivots, "high", left["pivot_index"], head["pivot_index"])
    right_neck = _between(pivots, "high", head["pivot_index"], right["pivot_index"])
    if not left_neck or not right_neck:
        return None
    left_high = max(left_neck, key=lambda pivot: pivot["price"])
    right_high = max(right_neck, key=lambda pivot: pivot["price"])
    neckline = min(left_high["price"], right_high["price"])
    return {
        "name": "头肩底",
        "direction": "bullish",
        "confirmed_at": max(right["confirmed_at"], right_high["confirmed_at"]),
        "active": close > neckline,
        "neckline": round(neckline, 3),
        "detail": f"左肩 {left['price']:.2f} / 头 {head['price']:.2f} / 右肩 {right['price']:.2f}",
        "points": [
            _pivot_point(left),
            _pivot_point(left_high),
            _pivot_point(head),
            _pivot_point(right_high),
            _pivot_point(right),
        ],
    }


def _detect_m_top(
    pivots: list[dict[str, Any]], close: float, tolerance: float = 0.06
) -> dict[str, Any] | None:
    highs = _last_of(pivots, "high", 2)
    if len(highs) < 2:
        return None
    first, second = highs
    if second["pivot_index"] <= first["pivot_index"] or not _similar(first["price"], second["price"], tolerance):
        return None
    between = _between(pivots, "low", first["pivot_index"], second["pivot_index"])
    if not between:
        return None
    neckline = min(between, key=lambda pivot: pivot["price"])
    peak = max(first["price"], second["price"])
    if (peak - neckline["price"]) / peak < 0.03:
        return None
    return {
        "name": "M头",
        "direction": "bearish",
        "confirmed_at": max(second["confirmed_at"], neckline["confirmed_at"]),
        "active": close < neckline["price"],
        "neckline": round(neckline["price"], 3),
        "detail": f"双顶 {first['price']:.2f} / {second['price']:.2f}，颈线 {neckline['price']:.2f}",
        "points": sorted(
            [
                _pivot_point(first),
                _pivot_point(neckline),
                _pivot_point(second),
            ],
            key=lambda item: item["trade_date"],
        ),
    }


def _detect_head_shoulders_top(
    pivots: list[dict[str, Any]], close: float, tolerance: float = 0.08
) -> dict[str, Any] | None:
    highs = _last_of(pivots, "high", 3)
    if len(highs) < 3:
        return None
    left, head, right = highs
    if not (head["price"] > left["price"] and head["price"] > right["price"]):
        return None
    if not _similar(left["price"], right["price"], tolerance):
        return None
    left_neck = _between(pivots, "low", left["pivot_index"], head["pivot_index"])
    right_neck = _between(pivots, "low", head["pivot_index"], right["pivot_index"])
    if not left_neck or not right_neck:
        return None
    left_low = min(left_neck, key=lambda pivot: pivot["price"])
    right_low = min(right_neck, key=lambda pivot: pivot["price"])
    neckline = max(left_low["price"], right_low["price"])
    return {
        "name": "头肩顶",
        "direction": "bearish",
        "confirmed_at": max(right["confirmed_at"], right_low["confirmed_at"]),
        "active": close < neckline,
        "neckline": round(neckline, 3),
        "detail": f"左肩 {left['price']:.2f} / 头 {head['price']:.2f} / 右肩 {right['price']:.2f}",
        "points": [
            _pivot_point(left),
            _pivot_point(left_low),
            _pivot_point(head),
            _pivot_point(right_low),
            _pivot_point(right),
        ],
    }


def _detect_wedges(pivots: list[dict[str, Any]], close: float) -> list[dict[str, Any]]:
    highs = _last_of(pivots, "high", 2)
    lows = _last_of(pivots, "low", 2)
    if len(highs) < 2 or len(lows) < 2:
        return []
    high_first, high_second = highs
    low_first, low_second = lows
    if high_second["pivot_index"] <= high_first["pivot_index"]:
        return []
    if low_second["pivot_index"] <= low_first["pivot_index"]:
        return []
    range_first = high_first["price"] - low_first["price"]
    range_second = high_second["price"] - low_second["price"]
    if range_first <= 0:
        return []
    converging = range_second < range_first
    confirmed_at = max(
        high_second["confirmed_at"],
        low_second["confirmed_at"],
    )
    patterns: list[dict[str, Any]] = []
    if (
        high_second["price"] < high_first["price"]
        and low_second["price"] < low_first["price"]
        and converging
    ):
        patterns.append(
            {
                "name": "下降楔形",
                "direction": "bullish",
                "confirmed_at": confirmed_at,
                "active": close > high_second["price"],
                "neckline": round(high_second["price"], 3),
                "detail": f"高点 {high_first['price']:.2f}→{high_second['price']:.2f}，低点 {low_first['price']:.2f}→{low_second['price']:.2f}",
                "points": sorted(
                    [
                        _pivot_point(high_first),
                        _pivot_point(low_first),
                        _pivot_point(low_second),
                        _pivot_point(high_second),
                    ],
                    key=lambda item: item["trade_date"],
                ),
            }
        )
    if (
        high_second["price"] > high_first["price"]
        and low_second["price"] > low_first["price"]
        and converging
    ):
        patterns.append(
            {
                "name": "上升楔形",
                "direction": "bearish",
                "confirmed_at": confirmed_at,
                "active": close < low_second["price"],
                "neckline": round(low_second["price"], 3),
                "detail": f"高点 {high_first['price']:.2f}→{high_second['price']:.2f}，低点 {low_first['price']:.2f}→{low_second['price']:.2f}",
                "points": sorted(
                    [
                        _pivot_point(high_first),
                        _pivot_point(low_first),
                        _pivot_point(low_second),
                        _pivot_point(high_second),
                    ],
                    key=lambda item: item["trade_date"],
                ),
            }
        )
    return patterns


def _detect_rounding_bottom(data: pd.DataFrame, min_bars: int = 60) -> dict[str, Any] | None:
    """A U-shaped base: the lowest point sits in the middle and both rims recover."""
    closes = data["close"].to_numpy(dtype=float)
    if len(closes) < min_bars:
        return None
    window = closes[-min(120, len(closes)) :]
    size = len(window)
    low_index = int(np.argmin(window))
    if not (0.25 * size <= low_index <= 0.75 * size):
        return None
    low = float(window[low_index])
    left_max = float(window[: low_index + 1].max())
    right_max = float(window[low_index:].max())
    if low <= 0 or not _similar(left_max, right_max, 0.15):
        return None
    if (max(left_max, right_max) - low) / low < 0.06:
        return None
    if window[-1] < low * 1.04:
        return None
    edge = max(5, size // 8)
    neckline = max(float(window[:edge].max()), float(window[-edge - 1 : -1].max()))
    close = float(window[-1])
    return {
        "name": "圆弧底",
        "direction": "bullish",
        "confirmed_at": pd.Timestamp(data["trade_date"].iloc[-1]),
        "active": close > neckline,
        "neckline": round(neckline, 3),
        "detail": f"{size} 根K线圆弧底，底部 {low:.2f}，右端回升 {(close / low - 1) * 100:.1f}%",
        "points": _sample_bar_points(data, len(data) - size, len(data) - 1, 12),
    }


def _detect_cup_and_handle(data: pd.DataFrame, min_bars: int = 40) -> dict[str, Any] | None:
    """Cup with a shallow handle near the right rim, confirmed on rim breakout."""
    closes = data["close"].to_numpy(dtype=float)
    size = len(closes)
    if size < min_bars:
        return None
    handle_len = max(4, min(12, size // 10))
    cup = closes[:-handle_len]
    handle = closes[-handle_len:]
    if len(cup) < 30:
        return None
    low_index = int(np.argmin(cup))
    if not (0.25 * len(cup) <= low_index <= 0.75 * len(cup)):
        return None
    left_rim = float(cup[: low_index + 1].max())
    right_rim = float(cup[low_index:].max())
    if not _similar(left_rim, right_rim, 0.10):
        return None
    cup_low = float(cup[low_index])
    rim = max(left_rim, right_rim)
    if rim <= 0 or (rim - cup_low) / rim < 0.08:
        return None
    handle_low = float(handle.min())
    if handle_low < cup_low + 0.5 * (rim - cup_low):
        return None
    pullback = (right_rim - handle_low) / right_rim
    if pullback > 0.15:
        return None
    close = float(closes[-1])
    return {
        "name": "杯柄",
        "direction": "bullish",
        "confirmed_at": pd.Timestamp(data["trade_date"].iloc[-1]),
        "active": close > right_rim,
        "neckline": round(right_rim, 3),
        "detail": f"杯深 {(rim - cup_low) / rim * 100:.1f}%，柄部回撤 {pullback * 100:.1f}%",
        "points": _sample_bar_points(data, 0, len(data) - 1, 12),
    }


def _detect_triangle(
    pivots: list[dict[str, Any]], close: float, tolerance: float = 0.03
) -> dict[str, Any] | None:
    """Ascending / descending / symmetrical triangle from the last two touches."""
    highs = _last_of(pivots, "high", 2)
    lows = _last_of(pivots, "low", 2)
    if len(highs) < 2 or len(lows) < 2:
        return None
    high_first, high_second = highs
    low_first, low_second = lows
    if high_second["pivot_index"] <= high_first["pivot_index"]:
        return None
    if low_second["pivot_index"] <= low_first["pivot_index"]:
        return None
    flat_high = _similar(high_first["price"], high_second["price"], tolerance)
    flat_low = _similar(low_first["price"], low_second["price"], tolerance)
    falling_highs = high_second["price"] <= high_first["price"] * 0.99
    rising_lows = low_second["price"] >= low_first["price"] * 1.01
    confirmed_at = max(high_second["confirmed_at"], low_second["confirmed_at"])

    if flat_high and rising_lows:
        upper = max(high_first["price"], high_second["price"])
        return {
            "name": "上升三角形",
            "direction": "bullish",
            "confirmed_at": confirmed_at,
            "active": close > upper,
            "neckline": round(upper, 3),
            "detail": f"上沿 {upper:.2f} 走平，低点 {low_first['price']:.2f}→{low_second['price']:.2f} 抬高",
            "points": sorted(
                [
                    _pivot_point(high_first),
                    _pivot_point(low_first),
                    _pivot_point(low_second),
                    _pivot_point(high_second),
                ],
                key=lambda item: item["trade_date"],
            ),
        }
    if flat_low and falling_highs:
        lower = min(low_first["price"], low_second["price"])
        return {
            "name": "下降三角形",
            "direction": "bearish",
            "confirmed_at": confirmed_at,
            "active": close < lower,
            "neckline": round(lower, 3),
            "detail": f"下沿 {lower:.2f} 走平，高点 {high_first['price']:.2f}→{high_second['price']:.2f} 下移",
            "points": sorted(
                [
                    _pivot_point(high_first),
                    _pivot_point(low_first),
                    _pivot_point(low_second),
                    _pivot_point(high_second),
                ],
                key=lambda item: item["trade_date"],
            ),
        }
    if falling_highs and rising_lows:
        upper = high_second["price"]
        lower = low_second["price"]
        direction = "bullish" if close >= (upper + lower) / 2 else "bearish"
        return {
            "name": "对称三角形",
            "direction": direction,
            "confirmed_at": confirmed_at,
            "active": close > upper or close < lower,
            "neckline": round(upper, 3),
            "detail": f"高点 {high_first['price']:.2f}→{high_second['price']:.2f} 下移，低点 {low_first['price']:.2f}→{low_second['price']:.2f} 抬高",
            "points": sorted(
                [
                    _pivot_point(high_first),
                    _pivot_point(low_first),
                    _pivot_point(low_second),
                    _pivot_point(high_second),
                ],
                key=lambda item: item["trade_date"],
            ),
        }
    return None


def _detect_flag(data: pd.DataFrame, min_bars: int = 40) -> dict[str, Any] | None:
    """Pole followed by a tight counter-trend flag; breakout confirms direction."""
    closes = data["close"].to_numpy(dtype=float)
    size = len(closes)
    if size < min_bars:
        return None
    flag_len = max(4, min(12, size // 12))
    pole_len = max(5, min(15, size // 8))
    if size < flag_len + pole_len + 5:
        return None
    flag = closes[-flag_len:]
    prior_flag = flag[:-1] if len(flag) > 1 else flag
    pole_end = float(closes[-flag_len - 1])
    pole_start = float(closes[-flag_len - pole_len - 1])
    if pole_start <= 0:
        return None
    pole_return = pole_end / pole_start - 1
    pole_height = pole_end - pole_start
    if abs(pole_return) < 0.08 or pole_height == 0:
        return None
    flag_high = float(prior_flag.max())
    flag_low = float(prior_flag.min())
    if (flag_high - flag_low) / abs(pole_height) > 0.6:
        return None
    close = float(closes[-1])
    confirmed_at = pd.Timestamp(data["trade_date"].iloc[-1])

    if pole_return > 0:
        if flag_low < pole_start + 0.4 * pole_height:
            return None
        return {
            "name": "旗形",
            "direction": "bullish",
            "confirmed_at": confirmed_at,
            "active": close > flag_high,
            "neckline": round(flag_high, 3),
            "detail": f"上升旗杆 +{pole_return * 100:.1f}%，旗面回撤 {(pole_end - flag_low) / pole_height * 100:.1f}%",
            "points": [
                _bar_point(data, size - flag_len - pole_len - 1),
                _bar_point(data, size - flag_len - 1),
                _bar_point(data, size - 1),
            ],
        }
    if flag_high > pole_start + 0.4 * pole_height:
        return None
    return {
        "name": "旗形",
        "direction": "bearish",
        "confirmed_at": confirmed_at,
        "active": close < flag_low,
        "neckline": round(flag_low, 3),
        "detail": f"下降旗杆 {pole_return * 100:.1f}%，旗面反弹 {(flag_high - pole_end) / abs(pole_height) * 100:.1f}%",
        "points": [
            _bar_point(data, size - flag_len - pole_len - 1),
            _bar_point(data, size - flag_len - 1),
            _bar_point(data, size - 1),
        ],
    }


def _detect_box(
    data: pd.DataFrame,
    pivots: list[dict[str, Any]],
    min_bars: int = 30,
    max_bars: int = 90,
    tolerance: float = 0.03,
) -> dict[str, Any] | None:
    """Horizontal rectangle with at least two touches on each boundary."""
    size = len(data)
    if size < min_bars:
        return None
    lookback = min(max_bars, size)
    start = size - lookback
    recent = [pivot for pivot in pivots if pivot["pivot_index"] >= start]
    highs = [pivot for pivot in recent if pivot["kind"] == "high"]
    lows = [pivot for pivot in recent if pivot["kind"] == "low"]
    if len(highs) < 2 or len(lows) < 2:
        return None
    upper = max(pivot["price"] for pivot in highs)
    lower = min(pivot["price"] for pivot in lows)
    if lower <= 0 or upper <= lower:
        return None
    if (upper - lower) / lower > 0.18:
        return None
    touches_upper = sum(1 for pivot in highs if abs(pivot["price"] - upper) / upper <= tolerance)
    touches_lower = sum(1 for pivot in lows if abs(pivot["price"] - lower) / lower <= tolerance)
    if touches_upper < 2 or touches_lower < 2:
        return None
    close = float(data["close"].iloc[-1])
    if close > upper:
        direction, active = "bullish", True
    elif close < lower:
        direction, active = "bearish", True
    else:
        direction = "bullish" if close >= (upper + lower) / 2 else "bearish"
        active = False
    return {
        "name": "箱体整理",
        "direction": direction,
        "confirmed_at": pd.Timestamp(data["trade_date"].iloc[-1]),
        "active": active,
        "neckline": round(upper if direction == "bullish" else lower, 3),
        "detail": f"箱体 {lower:.2f}-{upper:.2f}，振幅 {(upper - lower) / lower * 100:.1f}%",
        "points": [
            {"trade_date": pd.Timestamp(data["trade_date"].iloc[start]), "price": round(upper, 3)},
            {"trade_date": pd.Timestamp(data["trade_date"].iloc[-1]), "price": round(upper, 3)},
            {"trade_date": pd.Timestamp(data["trade_date"].iloc[-1]), "price": round(lower, 3)},
            {"trade_date": pd.Timestamp(data["trade_date"].iloc[start]), "price": round(lower, 3)},
            {"trade_date": pd.Timestamp(data["trade_date"].iloc[start]), "price": round(upper, 3)},
        ],
    }


def detect_patterns(
    data: pd.DataFrame, pivots: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Recognise basic reversal/continuation patterns from confirmed pivots."""
    if pivots is None:
        pivots = detect_confirmed_pivots(data)
    if data.empty:
        return []
    close = float(data["close"].iloc[-1])
    patterns: list[dict[str, Any]] = []
    if pivots:
        for detector in (
            _detect_w_bottom,
            _detect_head_shoulders_bottom,
            _detect_m_top,
            _detect_head_shoulders_top,
        ):
            found = detector(pivots, close)
            if found:
                patterns.append(found)
        patterns.extend(_detect_wedges(pivots, close))
        triangle = _detect_triangle(pivots, close)
        if triangle:
            patterns.append(triangle)
        box = _detect_box(data, pivots)
        if box:
            patterns.append(box)
    for detector in (_detect_rounding_bottom, _detect_cup_and_handle, _detect_flag):
        found = detector(data)
        if found:
            patterns.append(found)
    return patterns


# ---------------------------------------------------------------------------
# Scoring, signals, position sizing
# ---------------------------------------------------------------------------
def score_factors(
    data: pd.DataFrame,
    trends: dict[str, dict[str, Any]],
    patterns: list[dict[str, Any]],
) -> dict[str, float]:
    """Return the six factor scores plus the 0-100 total."""
    last = data.iloc[-1]
    close = _number(last.get("close"))
    rsi = _number(last.get("rsi14"))
    ma20 = _number(last.get("ma20"))
    ma60 = _number(last.get("ma60"))

    trend_score = 0.0
    for key, weight in (("monthly", 8.0), ("weekly", 7.0), ("daily", 5.0)):
        state = trends.get(key, {}).get("trend")
        if state == "up":
            trend_score += weight
        elif state == "sideways":
            trend_score += weight * 0.4

    momentum_score = 0.0
    dif = _number(last.get("macd_dif"))
    dea = _number(last.get("macd_dea"))
    hist = _number(last.get("macd_hist"))
    if hist is not None and hist > 0:
        momentum_score += 6
    if dif is not None and dea is not None and dif > dea:
        momentum_score += 4
    if rsi is not None:
        if 45 <= rsi <= 70:
            momentum_score += 6
        elif 35 <= rsi < 45 or 70 < rsi <= 80:
            momentum_score += 3
    if (_number(last.get("return_20d")) or 0) > 0:
        momentum_score += 2
    if (_number(last.get("return_60d")) or 0) > 0:
        momentum_score += 2

    volume_score = 0.0
    volume_ratio = _number(last.get("volume_ratio"))
    if volume_ratio is not None:
        if volume_ratio >= 1.5:
            volume_score += 8
        elif volume_ratio >= 1.0:
            volume_score += 5
        elif volume_ratio >= 0.8:
            volume_score += 2
    volume_ma5 = _number(last.get("volume_ma5"))
    volume_ma20 = _number(last.get("volume_ma20"))
    if close is not None and ma20 is not None and close > ma20:
        if volume_ma5 is not None and volume_ma20 is not None and volume_ma5 > volume_ma20:
            volume_score += 4
    if close is not None and ma60 is not None and close > ma60:
        volume_score += 3

    bullish = sum(1 for pattern in patterns if pattern["direction"] == "bullish" and pattern.get("active"))
    bearish = sum(1 for pattern in patterns if pattern["direction"] == "bearish" and pattern.get("active"))
    pattern_score = max(0.0, min(15.0, bullish * 7.5 - bearish * 7.5))

    risk_score = 0.0
    atr_pct = _number(last.get("atr_pct"))
    if atr_pct is not None:
        if 1 <= atr_pct <= 5:
            risk_score += 8
        elif atr_pct <= 8:
            risk_score += 4
        elif atr_pct <= 12:
            risk_score += 2
    drawdown = _number(last.get("drawdown_60d"))
    if drawdown is not None:
        if drawdown >= -10:
            risk_score += 7
        elif drawdown >= -20:
            risk_score += 4
        elif drawdown >= -30:
            risk_score += 2

    relative_score = 0.0
    if rsi is not None:
        if 50 <= rsi <= 70:
            relative_score += 9
        elif 40 <= rsi < 50:
            relative_score += 5
        elif 70 < rsi <= 80:
            relative_score += 3
        elif 30 <= rsi < 40:
            relative_score += 2
    if close is not None and ma20 is not None and close > ma20:
        relative_score += 3
    if close is not None and ma60 is not None and close > ma60:
        relative_score += 3

    factors = {
        "trend": round(min(20.0, trend_score), 1),
        "momentum": round(min(20.0, momentum_score), 1),
        "volume": round(min(15.0, volume_score), 1),
        "pattern": round(pattern_score, 1),
        "risk": round(min(15.0, risk_score), 1),
        "relative_strength": round(min(15.0, relative_score), 1),
    }
    factors["total"] = round(sum(factors.values()), 1)
    return factors


def derive_signal(
    factors: dict[str, float],
    trends: dict[str, dict[str, Any]],
    patterns: list[dict[str, Any]],
    data: pd.DataFrame,
    *,
    entry_score: float = 70,
    exit_score: float = 45,
) -> dict[str, Any]:
    total = factors["total"]
    last = data.iloc[-1]
    close = _number(last.get("close")) or 0.0
    ma60 = _number(last.get("ma60"))
    up_count = sum(
        1 for key in ("monthly", "weekly", "daily")
        if trends.get(key, {}).get("trend") == "up"
    )
    bearish_active = [
        pattern["name"] for pattern in patterns
        if pattern["direction"] == "bearish" and pattern.get("active")
    ]
    bullish_active = [
        pattern["name"] for pattern in patterns
        if pattern["direction"] == "bullish" and pattern.get("active")
    ]
    daily_down = trends.get("daily", {}).get("trend") == "down"

    if bearish_active or total < exit_score or (daily_down and ma60 is not None and close < ma60):
        action, title = "exit", "退出观察"
        detail = "出现看跌形态或评分跌破阈值，优先控制回撤。"
        if bearish_active:
            detail = f"已确认看跌形态：{'、'.join(bearish_active)}，优先退出观察。"
    elif total >= entry_score and up_count >= 2 and not bearish_active:
        action, title = "buy_watch", "买入观察"
        detail = f"评分 {total}，{up_count} 个周期趋势向上，可纳入买入观察。"
    else:
        action, title = "hold", "持有观察"
        detail = f"评分 {total}，趋势共振不足，暂以持有/观望为主。"

    return {
        "action": action,
        "title": title,
        "detail": detail,
        "total_score": total,
        "up_timeframes": up_count,
        "bullish_patterns": bullish_active,
        "bearish_patterns": bearish_active,
    }


def calculate_position(
    data: pd.DataFrame,
    capital: float,
    *,
    risk_pct: float = 0.01,
    atr_multiple: float = 2.0,
    max_position_pct: float = 0.30,
) -> dict[str, Any]:
    last = data.iloc[-1]
    close = _number(last.get("close")) or 0.0
    atr = _number(last.get("atr14"))
    if close <= 0:
        raise ValueError("收盘价必须为正数")
    if atr is None or atr <= 0:
        atr = close * 0.03
    stop_price = max(0.01, close - atr_multiple * atr)
    risk_per_share = close - stop_price
    risk_budget = capital * risk_pct
    quantity_by_risk = int(risk_budget // risk_per_share // LOT_SIZE) * LOT_SIZE if risk_per_share > 0 else 0
    quantity_by_cap = int(capital * max_position_pct // close // LOT_SIZE) * LOT_SIZE
    quantity = max(0, min(quantity_by_risk, quantity_by_cap))
    return {
        "capital": round(capital, 2),
        "close": round(close, 3),
        "atr14": round(atr, 3),
        "stop_price": round(stop_price, 3),
        "risk_per_share": round(risk_per_share, 3),
        "risk_budget": round(risk_budget, 2),
        "risk_pct": risk_pct,
        "atr_multiple": atr_multiple,
        "max_position_pct": max_position_pct,
        "suggested_quantity": quantity,
        "position_value": round(quantity * close, 2),
        "position_pct": round(quantity * close / capital * 100, 2) if capital > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Analysis entry point
# ---------------------------------------------------------------------------
def analyze_long_term(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    risk_pct: float = 0.01,
    atr_multiple: float = 2.0,
    max_position_pct: float = 0.30,
) -> dict[str, Any]:
    """Run the complete medium/long-term analysis for one symbol."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital 必须为正数")
    data = add_long_term_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"中长期策略至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")

    weekly = _trend_frame(_resample_ohlcv(data, "W-FRI"), 5, 20, 5)
    monthly = _trend_frame(_resample_ohlcv(data, "ME"), 3, 6, 3)
    daily = _trend_frame(data.set_index("trade_date"), 5, 20, 5)

    trends = {
        "monthly": _trend_summary(monthly, "monthly", 6),
        "weekly": _trend_summary(weekly, "weekly", 20),
        "daily": _trend_summary(daily, "daily", 20),
    }

    pivots = detect_confirmed_pivots(data)
    patterns = detect_patterns(data, pivots)
    factors = score_factors(data, trends, patterns)
    signal = derive_signal(factors, trends, patterns, data)
    position = calculate_position(
        data,
        initial_capital,
        risk_pct=risk_pct,
        atr_multiple=atr_multiple,
        max_position_pct=max_position_pct,
    )

    last = data.iloc[-1]
    return {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "as_of_date": pd.Timestamp(last["trade_date"]).date().isoformat(),
        "bar_count": int(len(data)),
        "indicators": {
            "close": _round(last.get("close")),
            "atr14": _round(last.get("atr14")),
            "atr_pct": _round(last.get("atr_pct")),
            "rsi14": _round(last.get("rsi14")),
            "macd_dif": _round(last.get("macd_dif")),
            "macd_dea": _round(last.get("macd_dea")),
            "macd_hist": _round(last.get("macd_hist")),
            "ma5": _round(last.get("ma5")),
            "ma10": _round(last.get("ma10")),
            "ma20": _round(last.get("ma20")),
            "ma60": _round(last.get("ma60")),
            "volume_ma5": _round(last.get("volume_ma5")),
            "volume_ma20": _round(last.get("volume_ma20")),
            "volume_ratio": _round(last.get("volume_ratio")),
            "return_20d": _round(last.get("return_20d")),
            "return_60d": _round(last.get("return_60d")),
        },
        "trends": trends,
        "pivots": [_serialise_pivot(pivot) for pivot in pivots[-12:]],
        "patterns": [_serialise_pattern(pattern) for pattern in patterns],
        "chart": _serialise_chart(data),
        "factor_scores": {key: value for key, value in factors.items() if key != "total"},
        "total_score": factors["total"],
        "signal": signal,
        "position": position,
    }


# ---------------------------------------------------------------------------
# Simplified backtest
# ---------------------------------------------------------------------------
def backtest_long_term(
    bars: pd.DataFrame,
    *,
    symbol: str | None = None,
    initial_capital: float = 100_000,
    entry_score: float = 70,
    exit_score: float = 45,
    risk_pct: float = 0.01,
    atr_multiple: float = 2.0,
    max_position_pct: float = 0.30,
    cost_rate: float = 0.001,
) -> dict[str, Any]:
    """Simplified daily backtest: signal at close, execution at next open."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital 必须为正数")
    data = add_long_term_indicators(bars)
    if len(data) < MIN_DAILY_BARS:
        raise ValueError(f"中长期回测至少需要 {MIN_DAILY_BARS} 根日线，当前只有 {len(data)} 根")

    weekly = _trend_frame(_resample_ohlcv(data, "W-FRI"), 5, 20, 5)
    monthly = _trend_frame(_resample_ohlcv(data, "ME"), 3, 6, 3)
    daily = _trend_frame(data.set_index("trade_date"), 5, 20, 5)
    merged = _attach_timeframe_trend(data, weekly, "weekly")
    merged = _attach_timeframe_trend(merged, monthly, "monthly")
    merged = _attach_timeframe_trend(merged, daily, "daily")

    pivots = detect_confirmed_pivots(data)
    cash = float(initial_capital)
    quantity = 0
    entry: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []

    warmup = max(130, MIN_DAILY_BARS - 120)
    for index in range(len(data)):
        row = merged.iloc[index]
        trade_date = pd.Timestamp(data["trade_date"].iloc[index])
        open_price = float(data["open"].iloc[index])
        low_price = float(data["low"].iloc[index])
        close_price = float(data["close"].iloc[index])

        if pending and index >= warmup:
            if pending["side"] == "buy" and quantity == 0:
                affordable = int(cash // (open_price * (1 + cost_rate)) // LOT_SIZE) * LOT_SIZE
                buy_quantity = min(pending["quantity"], affordable)
                if buy_quantity > 0:
                    cash -= buy_quantity * open_price * (1 + cost_rate)
                    quantity = buy_quantity
                    entry = {
                        "date": trade_date.date().isoformat(),
                        "price": open_price,
                        "stop_price": pending["stop_price"],
                        "quantity": buy_quantity,
                    }
            elif pending["side"] == "sell" and quantity > 0 and entry:
                exit_price = open_price
                cash += quantity * exit_price * (1 - cost_rate)
                trades.append(_close_trade(entry, trade_date, exit_price, quantity, pending["reason"], cost_rate))
                quantity = 0
                entry = None
            pending = None

        if entry and quantity > 0 and low_price <= entry["stop_price"]:
            exit_price = min(open_price, entry["stop_price"])
            cash += quantity * exit_price * (1 - cost_rate)
            trades.append(_close_trade(entry, trade_date, exit_price, quantity, "ATR止损", cost_rate))
            quantity = 0
            entry = None

        equity_curve.append(
            {"trade_date": trade_date.date().isoformat(), "equity": round(cash + quantity * close_price, 2)}
        )

        if index < warmup or index >= len(data) - 1:
            continue

        trends = {
            "daily": {"trend": row.get("daily_trend")},
            "weekly": {"trend": row.get("weekly_trend")},
            "monthly": {"trend": row.get("monthly_trend")},
        }
        available = pivots_as_of(pivots, trade_date)
        window = data.iloc[: index + 1]
        patterns = detect_patterns(window, available)
        factors = score_factors(window, trends, patterns)
        signal = derive_signal(
            factors, trends, patterns, window,
            entry_score=entry_score, exit_score=exit_score,
        )

        if quantity == 0 and signal["action"] == "buy_watch":
            position = calculate_position(
                window,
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
            pending = {"side": "sell", "reason": "信号退出"}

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
        "execution": "收盘生成信号，次日开盘成交；ATR 止损盘中触发",
        "trades": trades,
        "equity_curve": equity_curve,
    }


def _close_trade(
    entry: dict[str, Any],
    exit_date: pd.Timestamp,
    exit_price: float,
    quantity: int,
    reason: str,
    cost_rate: float,
) -> dict[str, Any]:
    gross = (exit_price - entry["price"]) * quantity
    fees = (entry["price"] + exit_price) * quantity * cost_rate
    pnl = gross - fees
    cost = entry["price"] * quantity
    return {
        "entry_date": entry["date"],
        "exit_date": exit_date.date().isoformat(),
        "entry_price": round(entry["price"], 3),
        "exit_price": round(exit_price, 3),
        "quantity": quantity,
        "pnl": round(pnl, 2),
        "return_pct": round(pnl / cost * 100, 2) if cost else 0.0,
        "exit_reason": reason,
    }


def _annualised(initial: float, final: float, equity_curve: list[dict[str, Any]]) -> float:
    if not equity_curve or initial <= 0 or final <= 0:
        return 0.0
    start = pd.Timestamp(equity_curve[0]["trade_date"])
    end = pd.Timestamp(equity_curve[-1]["trade_date"])
    days = max((end - start).days, 1)
    return round(((final / initial) ** (365 / days) - 1) * 100, 2)


def _max_drawdown(equity_curve: list[dict[str, Any]]) -> float:
    if not equity_curve:
        return 0.0
    values = np.array([point["equity"] for point in equity_curve], dtype=float)
    peaks = np.maximum.accumulate(values)
    drawdowns = (values / peaks - 1) * 100
    return round(float(drawdowns.min()), 2)


def _win_rate(trades: list[dict[str, Any]]) -> float | None:
    if not trades:
        return None
    wins = sum(1 for trade in trades if trade["pnl"] > 0)
    return round(wins / len(trades) * 100, 2)


def _profit_factor(trades: list[dict[str, Any]]) -> float | None:
    if not trades:
        return None
    gains = sum(trade["pnl"] for trade in trades if trade["pnl"] > 0)
    losses = abs(sum(trade["pnl"] for trade in trades if trade["pnl"] < 0))
    if losses == 0:
        return None
    return round(gains / losses, 2)


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------
def _serialise_pivot(pivot: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": pivot["kind"],
        "pivot_date": pivot["pivot_date"].date().isoformat(),
        "confirmed_at": pivot["confirmed_at"].date().isoformat(),
        "price": round(pivot["price"], 3),
    }


def _serialise_chart(data: pd.DataFrame, bars: int = CHART_BARS) -> list[dict[str, Any]]:
    """Return the recent close series so the UI can sketch the pattern."""
    window = data.tail(bars)
    return [
        {
            "trade_date": pd.Timestamp(row.trade_date).date().isoformat(),
            "close": round(float(row.close), 3),
        }
        for row in window.itertuples()
    ]


def _serialise_pattern(pattern: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": pattern["name"],
        "direction": pattern["direction"],
        "confirmed_at": pd.Timestamp(pattern["confirmed_at"]).date().isoformat(),
        "active": bool(pattern["active"]),
        "neckline": pattern["neckline"],
        "detail": pattern["detail"],
        "points": [
            {
                "trade_date": pd.Timestamp(point["trade_date"]).date().isoformat(),
                "price": round(float(point["price"]), 3),
            }
            for point in pattern.get("points") or []
        ],
    }


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _round(value: Any, digits: int = 3) -> float | None:
    result = _number(value)
    return round(result, digits) if result is not None else None
