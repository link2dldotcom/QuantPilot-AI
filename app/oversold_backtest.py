"""Backtrader implementation of the A-share oversold rebound strategy."""

from __future__ import annotations

import math
from typing import Any

import backtrader as bt
import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252
COMMISSION_RATE = 0.00025
STAMP_TAX_RATE = 0.0005
SLIPPAGE_RATE = 0.001
LOT_SIZE = 100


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
    ).fillna(False)

    data["sell_lower_break"] = (
        (close < data["lb"]) & (close.shift(1) < data["lb"].shift(1))
    ).fillna(False)
    # 使用前一日已知的20日最低价，避免将当日低点带入止损基准。
    prior_lowest = data["low"].shift(1).rolling(20, min_periods=20).min()
    data["sell_new_low"] = (close < prior_lowest * 0.98).fillna(False)
    data["sell_upper_band"] = (data["high"] >= data["ub"] * 0.99).fillna(False)
    data["sell_j_overbought"] = (data["j"] > 85).fillna(False)
    data["touch_mid"] = (data["high"] >= data["mb"]).fillna(False)
    return data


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
            reason = "upper_band" if bool(self.data.sell_upper_band[0]) else "j_overbought"
            self._submit(self.close(), reason)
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
        ("touch_mid", "touch_mid"),
        ("mb", "mb"),
        ("ub", "ub"),
        ("lb", "lb"),
        ("ma10_vol", "ma10_vol"),
    )


def backtest_oversold_rebound(
    bars: pd.DataFrame,
    initial_capital: float = 100_000,
) -> dict[str, Any]:
    """Run the specified long-only strategy on an OHLCV DataFrame."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number")
    data = add_oversold_indicators(bars)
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
        "entry_rule": "BOLL下轨支撑 + KDJ超卖拐头 + MACD绿柱缩短 + 成交量低于10/50日均量",
        "exit_rule": "中轨减半；中轨未放量站稳离场；上轨/J>85止盈；下轨破位/20日新低/-5%止损",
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
        "start_date": _date_key(data.iloc[0]["trade_date"]),
        "end_date": _date_key(data.iloc[-1]["trade_date"]),
        "trades": trades,
        "chart_data": chart_data,
    }


def _finite_or_none(value: object | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return round(number, 4) if math.isfinite(number) else None


def _date_key(value: object) -> str:
    return pd.Timestamp(value).date().isoformat()

