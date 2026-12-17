"""Backtrader implementation of the A-share oversold rebound strategy."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import backtrader as bt
import numpy as np
import pandas as pd

from app.market_filter import add_market_buy_filter, market_filter_check


TRADING_DAYS_PER_YEAR = 252
COMMISSION_RATE = 0.00025
STAMP_TAX_RATE = 0.0005
SLIPPAGE_RATE = 0.001
LOT_SIZE = 100
CHINA_TIMEZONE = timezone(timedelta(hours=8))
# 今日建议口径：大盘过滤通过的前提下，A-E 五项条件满足 3 条及以上即给出买入信号
OVERSOLD_ADVICE_MIN_PASSED = 3


def passes_fundamental_filter(
    *,
    is_st: bool,
    is_suspended: bool,
    profit_yoy_pct: float | None,
    pe_ttm: float | None,
) -> bool:
    """Return whether externally supplied, point-in-time fundamentals pass."""
    if is_st or is_suspended or profit_yoy_pct is None or pe_ttm is None:
        return False
    return (
        math.isfinite(profit_yoy_pct)
        and math.isfinite(pe_ttm)
        and profit_yoy_pct > 0
        and 0 < pe_ttm < 45
    )


def _recursive_sma(values: pd.Series, period: int, weight: int = 1) -> pd.Series:
    """通达信 SMA：Y=(M*X+(N-M)*Y')/N，从首个有效值递归平滑。"""
    result = pd.Series(np.nan, index=values.index, dtype=float)
    first_valid = values.first_valid_index()
    if first_valid is None:
        return result
    start = values.index.get_loc(first_valid)
    previous = float(values.loc[first_valid])
    result.iloc[start] = previous
    for position in range(start + 1, len(values)):
        current = values.iloc[position]
        if pd.isna(current):
            continue
        previous = (weight * float(current) + (period - weight) * previous) / period
        result.iloc[position] = previous
    return result


def add_oversold_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Calculate specified BOLL, MACD, recursive KDJ and volume indicators."""
    required = ("trade_date", "open", "high", "low", "close", "volume")
    missing = [column for column in required if column not in bars.columns]
    if missing:
        raise ValueError(f"Backtest data missing columns: {missing}")

    data = bars.copy().sort_values("trade_date").reset_index(drop=True)
    for column in ("open", "high", "low", "close", "volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[list(required)].isna().any().any():
        raise ValueError("Backtest data contains missing dates or OHLCV values")
    if not np.isfinite(data[["open", "high", "low", "close", "volume"]]).all().all():
        raise ValueError("Backtest OHLCV values must be finite")
    if (data[["open", "close", "low", "high"]] <= 0).any().any():
        raise ValueError("Backtest OHLC prices must be positive")

    close = data["close"]
    data["mb"] = close.rolling(20, min_periods=20).mean()
    boll_std = close.rolling(20, min_periods=20).std(ddof=0)
    data["ub"] = data["mb"] + 2 * boll_std
    data["lb"] = data["mb"] - 2 * boll_std

    fast = close.ewm(span=10, adjust=False, min_periods=10).mean()
    slow = close.ewm(span=21, adjust=False, min_periods=21).mean()
    data["dif"] = fast - slow
    data["dea"] = data["dif"].ewm(span=7, adjust=False, min_periods=7).mean()
    data["macd_hist"] = (data["dif"] - data["dea"]) * 2

    lowest = data["low"].rolling(9, min_periods=9).min()
    highest = data["high"].rolling(9, min_periods=9).max()
    price_range = highest - lowest
    rsv = ((close - lowest) / price_range.replace(0, np.nan) * 100).where(
        price_range.ne(0), 50.0
    )
    data["k"] = _recursive_sma(rsv, 3, 1)
    data["d"] = _recursive_sma(data["k"], 3, 1)
    data["j"] = 3 * data["k"] - 2 * data["d"]
    data["ma10_vol"] = data["volume"].rolling(10, min_periods=10).mean()
    data["ma50_vol"] = data["volume"].rolling(50, min_periods=50).mean()

    # 商品通道指数（CCI）：典型价相对20日均值的偏离程度。
    typical_price = (data["high"] + data["low"] + data["close"]) / 3
    typical_sma = typical_price.rolling(20, min_periods=20).mean()
    mean_deviation = typical_price.rolling(
        20, min_periods=20
    ).apply(
        lambda values: np.mean(np.abs(values - np.mean(values))),
        raw=True,
    )
    data["cci20"] = (
        (typical_price - typical_sma)
        / (0.015 * mean_deviation.replace(0, np.nan))
    )
    data["cci"] = data["cci20"]

    data["buy_signal"] = (
        (data["low"] <= data["lb"] * 1.015)
        & (close < data["mb"])
        & ((data["j"].shift(1) < 0) | (data["j"] < 0) | (data["k"] < 20))
        & (data["j"] > data["j"].shift(1))
        & ((data["dif"] < 0) | ((data["dif"].shift(1) >= 0) & (data["dif"] < 0)))
        & (data["macd_hist"] < 0)
        & (data["macd_hist"] > data["macd_hist"].shift(1))
        & (data["volume"] < data["ma10_vol"])
        & (data["volume"] < data["ma50_vol"])
        & (data["cci20"] < -100)
        & (data["cci20"] > data["cci20"].shift(1))
    ).fillna(False)

    data["sell_lower_break"] = (
        (close < data["lb"]) & (close.shift(1) < data["lb"].shift(1))
    ).fillna(False)
    # 使用前一日已知的20日最低价，避免将当日低点带入止损基准。
    prior_lowest = data["low"].shift(1).rolling(20, min_periods=20).min()
    data["sell_new_low"] = (close < prior_lowest * 0.98).fillna(False)
    data["sell_upper_band"] = (data["high"] >= data["ub"] * 0.99).fillna(False)
    data["sell_j_overbought"] = (data["j"] > 85).fillna(False)
    data["sell_cci_overbought"] = (data["cci20"] > 100).fillna(False)
    data["touch_mid"] = (data["high"] >= data["mb"]).fillna(False)
    return data


def _hourly_macd_context(
    bars: pd.DataFrame | None,
    signal_date: Any,
    as_of: datetime | None,
) -> tuple[float, float, float] | None:
    if bars is None or bars.empty:
        return None
    required = ("trade_time", "close")
    if any(column not in bars.columns for column in required):
        return None

    data = bars.loc[:, required].copy()
    data["trade_time"] = pd.to_datetime(data["trade_time"], errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = (
        data.dropna(subset=list(required))
        .sort_values("trade_time")
        .drop_duplicates("trade_time", keep="last")
    )
    signal_day = pd.Timestamp(signal_date).date()
    current = pd.Timestamp(as_of or datetime.now(CHINA_TIMEZONE))
    if current.tzinfo is not None:
        current = current.tz_convert(CHINA_TIMEZONE).tz_localize(None)
    data = data[
        (data["trade_time"].dt.date <= signal_day)
        & (data["trade_time"] + pd.Timedelta(minutes=60) <= current)
    ]
    if len(data) < 2:
        return None
    close = data["close"]
    fast = close.ewm(span=10, adjust=False, min_periods=10).mean()
    slow = close.ewm(span=21, adjust=False, min_periods=21).mean()
    dif = fast - slow
    dea = dif.ewm(span=7, adjust=False, min_periods=7).mean()
    macd_hist = (dif - dea) * 2
    values = (dif.iloc[-1], macd_hist.iloc[-2], macd_hist.iloc[-1])
    if any(pd.isna(value) for value in values) or not np.isfinite(values).all():
        return None
    return float(values[0]), float(values[1]), float(values[2])


class AShareCommission(bt.CommInfoBase):
    """A股费率：双边佣金，卖出另计印花税。"""

    params = (
        ("commission", COMMISSION_RATE),
        ("stamp_tax", STAMP_TAX_RATE),
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
        ("percabs", True),
    )

    def _getcommission(self, size: float, price: float, pseudoexec: bool) -> float:
        _ = pseudoexec
        amount = abs(size) * price
        commission = amount * self.p.commission
        return commission + (amount * self.p.stamp_tax if size < 0 else 0.0)


class OversoldReboundStrategy(bt.Strategy):
    """用收盘信号下单，市场单在下一交易日开盘成交。"""

    params = (("initial_capital", 100_000.0),)

    def __init__(self) -> None:
        self.pending_order = None
        self.order_reasons: dict[int, str] = {}
        self.entry_date: str | None = None
        self.entry_cash = 0.0
        self.entry_size = 0.0
        self.exit_proceeds = 0.0
        self.partial_taken = False
        self.confirm_mid = False
        self.completed_trades: list[dict[str, Any]] = []
        self.exit_events: list[tuple[str, str, float]] = []
        self.entry_events: list[tuple[str, str, float]] = []
        self.equity_curve: list[float] = []

    def next(self) -> None:
        self.equity_curve.append(float(self.broker.getvalue()))
        if self.pending_order is not None:
            return

        position_size = abs(float(self.position.size))
        if len(self) == self.data.buflen():
            return
        if not position_size:
            if (
                len(self) < self.data.buflen() - 1
                and bool(self.data.buy_signal[0])
            ):
                price = float(self.data.close[0])
                budget = float(self.broker.getcash())
                shares = math.floor(
                    budget / (price * (1 + SLIPPAGE_RATE + COMMISSION_RATE))
                    / LOT_SIZE
                ) * LOT_SIZE
                if shares:
                    self._submit(self.buy(size=shares), "buy")
            return

        if self.entry_date == bt.num2date(self.data.datetime[0]).date().isoformat():
            return

        if self.entry_date is not None:
            loss_pct = float(self.data.close[0]) / self.entry_price - 1
            if (
                bool(self.data.sell_lower_break[0])
                or bool(self.data.sell_new_low[0])
                or loss_pct <= -0.05
            ):
                self._submit(self.close(), "stop_loss")
                return

        if bool(self.data.sell_upper_band[0]) or bool(self.data.sell_j_overbought[0]):
            reason = (
                "upper_band"
                if bool(self.data.sell_upper_band[0])
                else "j_overbought"
            )
            self._submit(self.close(), reason)
            return

        if bool(self.data.sell_cci_overbought[0]):
            self._submit(self.close(), "cci_overbought")
            return

        if self.confirm_mid:
            failed_to_hold = (
                float(self.data.close[0]) < float(self.data.mb[0])
                or float(self.data.volume[0]) <= float(self.data.ma10_vol[0])
            )
            self.confirm_mid = False
            if failed_to_hold:
                self._submit(self.close(), "mid_rejection")
                return

        if not self.partial_taken and bool(self.data.touch_mid[0]):
            half_size = math.floor(position_size / 2 / LOT_SIZE) * LOT_SIZE
            if half_size == 0:
                self._submit(self.close(), "mid_target_small_position")
            else:
                self.confirm_mid = True
                self._submit(self.sell(size=half_size), "mid_target_partial")

    def notify_order(self, order: bt.Order) -> None:
        if order.status in (order.Submitted, order.Accepted):
            return
        if order.status in (order.Canceled, order.Margin, order.Rejected):
            self.pending_order = None
            return
        if order.status != order.Completed:
            return

        self.pending_order = None
        dt = bt.num2date(order.executed.dt).date().isoformat()
        size = abs(float(order.executed.size))
        value = size * float(order.executed.price)
        commission = float(order.executed.comm)
        reason = self.order_reasons.pop(order.ref, "")

        if order.isbuy():
            self.entry_date = dt
            self.entry_price = float(order.executed.price)
            self.entry_events.append((dt, "buy", self.entry_price))
            self.entry_cash = value + commission
            self.entry_size = size
            self.exit_proceeds = 0.0
            self.partial_taken = False
            return

        self.exit_proceeds += value - commission
        if reason == "mid_target_partial":
            self.partial_taken = True
            self.exit_events.append((dt, reason, float(order.executed.price)))
            return

        if abs(float(self.position.size)) < 0.5:
            if self.entry_date is not None:
                pnl = self.exit_proceeds - self.entry_cash
                self.completed_trades.append(
                    {
                        "entry_date": self.entry_date,
                        "exit_date": dt,
                        "entry_price": round(self.entry_price, 4),
                        "exit_price": round(float(order.executed.price), 4),
                        "pnl": round(pnl, 2),
                        "return_pct": round(pnl / self.entry_cash * 100, 4),
                        "exit_reason": reason,
                    }
                )
            self.exit_events.append((dt, reason, float(order.executed.price)))
            self.entry_date = None
            self.entry_cash = 0.0
            self.entry_size = 0.0
            self.exit_proceeds = 0.0
            self.partial_taken = False
            self.confirm_mid = False

    def _submit(self, order: bt.Order, reason: str) -> None:
        self.pending_order = order
        self.order_reasons[order.ref] = reason


class OversoldPandasData(bt.feeds.PandasData):
    lines = (
        "buy_signal",
        "sell_lower_break",
        "sell_new_low",
        "sell_upper_band",
        "sell_j_overbought",
        "sell_cci_overbought",
        "touch_mid",
        "mb",
        "ub",
        "lb",
        "ma10_vol",
    )
    params = (
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", -1),
        ("buy_signal", "buy_signal"),
        ("sell_lower_break", "sell_lower_break"),
        ("sell_new_low", "sell_new_low"),
        ("sell_upper_band", "sell_upper_band"),
        ("sell_j_overbought", "sell_j_overbought"),
        ("sell_cci_overbought", "sell_cci_overbought"),
        ("touch_mid", "touch_mid"),
        ("mb", "mb"),
        ("ub", "ub"),
        ("lb", "lb"),
        ("ma10_vol", "ma10_vol"),
    )


def backtest_oversold_rebound(
    bars: pd.DataFrame,
    initial_capital: float = 100_000,
    position_quantity: int = 0,
    cost_price: float | None = None,
    market_index_bars: pd.DataFrame | None = None,
    hourly_bars: pd.DataFrame | None = None,
    hourly_advice_as_of: datetime | None = None,
    hourly_advice_warning: str | None = None,
) -> dict[str, Any]:
    """Run the specified long-only strategy on an OHLCV DataFrame."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number")
    if position_quantity < 0:
        raise ValueError("position_quantity must not be negative")
    if cost_price is not None and (
        not math.isfinite(cost_price) or cost_price <= 0
    ):
        raise ValueError("cost_price must be a finite positive number")
    data = add_market_buy_filter(
        add_oversold_indicators(bars),
        market_index_bars,
    )
    if "cci20" not in data.columns:
        data["cci20"] = np.nan
    if "cci" not in data.columns:
        data["cci"] = data["cci20"]
    if "sell_cci_overbought" not in data.columns:
        data["sell_cci_overbought"] = False
    data["stock_buy_signal"] = data["buy_signal"]
    data["buy_signal"] = data["buy_signal"] & data["market_buy_allowed"]
    if len(data) < 50:
        raise ValueError(f"Insufficient history: got {len(data)} rows; need at least 50")

    feed_frame = data.copy()
    feed_frame["datetime"] = pd.to_datetime(feed_frame["trade_date"])
    feed_frame = feed_frame.set_index("datetime")
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(initial_capital)
    cerebro.broker.addcommissioninfo(AShareCommission())
    cerebro.broker.set_slippage_perc(
        perc=SLIPPAGE_RATE,
        slip_open=True,
        slip_limit=True,
        slip_match=True,
    )
    cerebro.adddata(OversoldPandasData(dataname=feed_frame))
    cerebro.addstrategy(OversoldReboundStrategy, initial_capital=initial_capital)
    strategies = cerebro.run()
    strategy: OversoldReboundStrategy = strategies[0]

    equity = pd.Series(strategy.equity_curve, dtype=float)
    if equity.empty:
        equity = pd.Series([initial_capital], dtype=float)
    ending_equity = float(cerebro.broker.getvalue())
    position_size = abs(float(strategy.position.size))
    if position_size:
        final_date = _date_key(data.iloc[-1]["trade_date"])
        final_price = float(data.iloc[-1]["close"]) * (1 - SLIPPAGE_RATE)
        final_value = position_size * final_price
        final_cost = final_value * (COMMISSION_RATE + STAMP_TAX_RATE)
        final_proceeds = final_value - final_cost
        ending_equity = float(cerebro.broker.getcash()) + final_proceeds
        if strategy.entry_date is not None:
            strategy.exit_proceeds += final_proceeds
            pnl = strategy.exit_proceeds - strategy.entry_cash
            strategy.completed_trades.append(
                {
                    "entry_date": strategy.entry_date,
                    "exit_date": final_date,
                    "entry_price": round(strategy.entry_price, 4),
                    "exit_price": round(final_price, 4),
                    "pnl": round(pnl, 2),
                    "return_pct": round(pnl / strategy.entry_cash * 100, 4),
                    "exit_reason": "end_of_period",
                }
            )
        strategy.exit_events.append((final_date, "end_of_period", final_price))
        if strategy.equity_curve:
            strategy.equity_curve[-1] = ending_equity
            equity.iloc[-1] = ending_equity
    returns = equity.pct_change().dropna()
    sharpe = (
        float(returns.mean() / returns.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        if len(returns) > 1 and returns.std(ddof=1) > 0
        else None
    )
    drawdown = equity / equity.cummax() - 1

    trades = strategy.completed_trades
    winning = [trade["return_pct"] for trade in trades if trade["return_pct"] > 0]
    losing = [trade["return_pct"] for trade in trades if trade["return_pct"] < 0]
    profit_loss_ratio = (
        (sum(winning) / len(winning)) / abs(sum(losing) / len(losing))
        if winning and losing
        else None
    )
    period_count = max(len(data) - 1, 1)
    annualized = (
        ((ending_equity / initial_capital) ** (TRADING_DAYS_PER_YEAR / period_count) - 1) * 100
        if ending_equity > 0
        else -100.0
    )
    buy_prices = {event_date: price for event_date, _, price in strategy.entry_events}
    sell_prices = {event_date: price for event_date, _, price in strategy.exit_events}
    chart_data = [
        {
            "trade_date": _date_key(row["trade_date"]),
            "close": round(float(row["close"]), 4),
            "mb": _finite_or_none(row["mb"]),
            "ub": _finite_or_none(row["ub"]),
            "lb": _finite_or_none(row["lb"]),
            "buy": _date_key(row["trade_date"]) in buy_prices,
            "sell": _date_key(row["trade_date"]) in sell_prices,
            "buy_price": _finite_or_none(
                buy_prices.get(_date_key(row["trade_date"]))
            ),
            "sell_price": _finite_or_none(
                sell_prices.get(_date_key(row["trade_date"]))
            ),
        }
        for _, row in data.iterrows()
    ]

    return {
        "strategy": "oversold_rebound",
        "entry_rule": (
            "历史回测使用日线MACD；今日建议使用60M MACD。"
            "BOLL下轨支撑 + KDJ超卖拐头 + MACD绿柱缩短 + 成交量低于10/50日均量"
            " + CCI(20)<-100且当日较前日回升；"
            "且上证综指收盘高于MA20或当日跌幅小于1.5%"
        ),
        "exit_rule": "中轨减半；中轨未放量站稳离场；上轨/J>85/CCI(20)>100止盈；下轨破位/20日新低/-5%止损",
        "execution": "next_open",
        "initial_capital": round(initial_capital, 2),
        "ending_equity": round(ending_equity, 2),
        "total_return_pct": round((ending_equity / initial_capital - 1) * 100, 4),
        "annualized_return_pct": round(annualized, 4),
        "max_drawdown_pct": round(float(drawdown.min()) * 100, 4),
        "win_rate_pct": round(len(winning) / len(trades) * 100, 4) if trades else None,
        "profit_loss_ratio": None if profit_loss_ratio is None else round(profit_loss_ratio, 4),
        "sharpe_ratio": None if sharpe is None else round(sharpe, 4),
        "trade_count": len(trades),
        "winning_trades": len(winning),
        "losing_trades": len(losing),
        "cost_per_side_pct": round(COMMISSION_RATE * 100, 4),
        "commission_rate_pct": COMMISSION_RATE * 100,
        "stamp_tax_rate_pct": STAMP_TAX_RATE * 100,
        "slippage_rate_pct": SLIPPAGE_RATE * 100,
        "fundamental_filter_applied": False,
        "today_advice": _oversold_today_advice(
            data,
            position_quantity,
            cost_price,
            _hourly_macd_context(
                hourly_bars,
                data.iloc[-1]["trade_date"],
                hourly_advice_as_of,
            ),
            hourly_advice_warning,
        ),
        "start_date": _date_key(data.iloc[0]["trade_date"]),
        "end_date": _date_key(data.iloc[-1]["trade_date"]),
        "trades": trades,
        "chart_data": chart_data,
    }


def _oversold_today_advice(
    data: pd.DataFrame,
    position_quantity: int,
    cost_price: float | None,
    hourly_macd: tuple[float, float, float] | None,
    hourly_macd_warning: str | None = None,
) -> dict[str, Any]:
    latest = data.iloc[-1]
    previous = data.iloc[-2]
    signal_date = _date_key(latest["trade_date"])
    execution = "下一交易日开盘"
    lower_band_limit = float(latest["lb"]) * 1.015
    j_oversold = (
        float(previous["j"]) < 0
        or float(latest["j"]) < 0
        or float(latest["k"]) < 20
    )
    a_passed = float(latest["low"]) <= lower_band_limit and float(latest["close"]) < float(latest["mb"])
    b_passed = j_oversold and float(latest["j"]) > float(previous["j"])
    c_passed = (
        None
        if hourly_macd is None
        else hourly_macd[0] < 0
        and hourly_macd[2] < 0
        and hourly_macd[2] > hourly_macd[1]
    )
    d_passed = (
        float(latest["volume"]) < float(latest["ma10_vol"])
        and float(latest["volume"]) < float(latest["ma50_vol"])
    )
    golden_cross = (
        float(previous["k"]) <= float(previous["d"])
        and float(latest["k"]) > float(latest["d"])
    )
    cci = latest.get("cci20", np.nan)
    previous_cci = previous.get("cci20", np.nan)
    cci_oversold_turn = (
        pd.notna(cci)
        and pd.notna(previous_cci)
        and float(cci) < -100
        and float(cci) > float(previous_cci)
    )
    cci_overbought = bool(latest.get("sell_cci_overbought", False))
    advice_condition_results = [
        a_passed,
        b_passed,
        c_passed is True,
        d_passed,
        cci_oversold_turn,
    ]
    advice_passed_count = sum(1 for passed in advice_condition_results if passed)
    advice_stock_buy_signal = advice_passed_count >= OVERSOLD_ADVICE_MIN_PASSED
    advice_buy_signal = bool(
        advice_stock_buy_signal and latest["market_buy_allowed"]
    )
    if pd.isna(cci):
        cci_description = "CCI(20) 数据不足"
    else:
        cci_description = (
            f"CCI(20) 前日{float(previous_cci):.1f} → 当日{float(cci):.1f}；"
            "买入需由-100以下回升"
        )
    if hourly_macd is None:
        macd_description = (
            "未取得足够的已完成60分钟K线，今日建议不以日线MACD替代。"
        )
    else:
        macd_description = (
            f"60M DIF {hourly_macd[0]:.4f}；MACD柱前根"
            f"{hourly_macd[1]:.4f} → 最新{hourly_macd[2]:.4f}；"
            "需DIF、柱体均在零轴下且绿柱缩短"
        )
    if hourly_macd_warning:
        macd_description = f"{macd_description} 数据源提示：{hourly_macd_warning}"
    checks = [
        {
            "name": "A 空间：逼近布林下轨",
            "passed": a_passed,
            "description": (
                f"最低价{float(latest['low']):.3f} ≤ 下轨×1.015 {lower_band_limit:.3f}；"
                f"收盘{float(latest['close']):.3f} < 中轨{float(latest['mb']):.3f}"
            ),
        },
        {
            "name": "B KDJ：深度超卖并拐头",
            "passed": b_passed,
            "description": (
                f"前日J {float(previous['j']):.1f}，当日J {float(latest['j']):.1f}，"
                f"K {float(latest['k']):.1f}；需曾处超卖区且J较前日上升"
            ),
        },
        {
            "name": "C MACD（60M）：空头动能衰减",
            "passed": c_passed,
            "description": macd_description,
        },
        {
            "name": "D 成交量：低于短中期均量",
            "passed": d_passed,
            "description": (
                f"成交量{float(latest['volume']):,.0f}；10日均量{float(latest['ma10_vol']):,.0f}；"
                f"50日均量{float(latest['ma50_vol']):,.0f}"
            ),
        },
        market_filter_check(latest),
        {
            "name": "E CCI：超卖回升",
            "passed": cci_oversold_turn,
            "description": cci_description,
        },
        {
            "name": "KDJ金叉（可选加分）",
            "passed": None,
            "description": "已金叉" if golden_cross else "未金叉；不参与 A-E 条件统计",
        },
    ]

    def advice(action: str, title: str, detail: str, quantity: int = 0):
        return {
            "action": action,
            "title": title,
            "detail": detail,
            "checks": checks,
            "signal_date": signal_date,
            "position_quantity": position_quantity,
            "suggested_quantity": quantity,
            "execution": execution,
        }

    if position_quantity == 0:
        if advice_stock_buy_signal and not bool(latest["market_buy_allowed"]):
            return advice(
                "wait",
                "大盘过滤未通过，暂停买入",
                f"个股 A-E 条件已满足 {advice_passed_count}/5 条（≥3 条），"
                "但上证综指未满足市场过滤条件或指数数据不可用，按规则暂停新买入。",
            )
        if advice_buy_signal:
            return advice(
                "buy",
                "出现策略买入信号",
                f"大盘过滤通过，A-E 五项条件满足 {advice_passed_count}/5 条"
                f"（阈值 {OVERSOLD_ADVICE_MIN_PASSED} 条）。"
                "信号在最新日线收盘后确认，按策略在下一交易日开盘评估执行。",
            )
        return advice(
            "wait",
            "暂不建议开仓",
            f"查看下方 A-E 条件检查；当前仅满足 {advice_passed_count}/5 条"
            f"（需≥{OVERSOLD_ADVICE_MIN_PASSED} 条），暂不按此策略开仓。",
        )

    close = float(latest["close"])
    loss_limit = cost_price is not None and close <= cost_price * 0.95
    if (
        bool(latest["sell_lower_break"])
        or bool(latest["sell_new_low"])
        or loss_limit
    ):
        reasons = []
        if bool(latest["sell_lower_break"]):
            reasons.append("连续两日收盘跌破布林下轨")
        if bool(latest["sell_new_low"]):
            reasons.append("收盘跌破前20日最低价的98%")
        if loss_limit:
            reasons.append("按持仓成本计算亏损达到5%")
        return advice("sell", "策略止损信号", "；".join(reasons) + "，策略信号建议退出持仓。", position_quantity)

    if (
        bool(latest["sell_upper_band"])
        or bool(latest["sell_j_overbought"])
        or cci_overbought
    ):
        if bool(latest["sell_upper_band"]):
            reason = "触及布林上轨"
        elif bool(latest["sell_j_overbought"]):
            reason = "KDJ J值超过85"
        else:
            reason = "CCI(20)超过100进入超买区"
        return advice("sell", "策略止盈信号", f"{reason}，策略信号建议退出持仓。", position_quantity)

    if bool(latest["touch_mid"]):
        half_quantity = (position_quantity // 2 // LOT_SIZE) * LOT_SIZE
        if half_quantity == 0:
            return advice(
                "sell",
                "中轨止盈信号",
                "触及布林中轨；持仓不足以按100股整手减半，策略信号建议退出剩余持仓。",
                position_quantity,
            )
        return advice(
            "reduce",
            "中轨分批止盈信号",
            "触及布林中轨，策略信号建议减持约一半；如次日未放量站稳中轨，再评估退出剩余持仓。",
            half_quantity,
        )

    return advice("hold", "暂持有并观察", "最新日线未触发策略止盈或止损条件。")


def _finite_or_none(value: object | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return round(number, 4) if math.isfinite(number) else None


def _date_key(value: object) -> str:
    return pd.Timestamp(value).date().isoformat()

