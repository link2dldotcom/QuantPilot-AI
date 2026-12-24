"""Backtrader implementation of the BOLL + KDJ + RSI strategy."""

from __future__ import annotations

import math
from typing import Any

import backtrader as bt
import numpy as np
import pandas as pd

from app.oversold_backtest import (
    AShareCommission,
    COMMISSION_RATE,
    LOT_SIZE,
    SLIPPAGE_RATE,
    STAMP_TAX_RATE,
    TRADING_DAYS_PER_YEAR,
)
from app.backtest_engine import prepare_execution_bars


def add_boll_kdj_rsi_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Calculate BOLL(20,2), KDJ(9,3,3), RSI(14) and the strategy signals."""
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

    # 1. BOLL (20, 2)
    data["boll_mid"] = close.rolling(20, min_periods=20).mean()
    boll_std = close.rolling(20, min_periods=20).std()
    data["boll_up"] = data["boll_mid"] + 2 * boll_std
    data["boll_low"] = data["boll_mid"] - 2 * boll_std
    # 带宽收口：当前带宽低于过去120根K线的20%分位数。
    data["boll_bw"] = (data["boll_up"] - data["boll_low"]) / data["boll_mid"]
    data["is_squeeze"] = (
        data["boll_bw"] < data["boll_bw"].rolling(120, min_periods=120).quantile(0.2)
    ).fillna(False)

    # 2. KDJ (9, 3, 3)，EMA 平滑 com=2 等价 alpha=1/3。
    low_9 = data["low"].rolling(9, min_periods=9).min()
    high_9 = data["high"].rolling(9, min_periods=9).max()
    price_range = (high_9 - low_9).replace(0, np.nan)
    rsv = ((close - low_9) / price_range * 100).where(price_range.ne(0), 50.0)
    data["kdj_k"] = rsv.ewm(com=2, adjust=False).mean()
    data["kdj_d"] = data["kdj_k"].ewm(com=2, adjust=False).mean()
    data["kdj_j"] = 3 * data["kdj_k"] - 2 * data["kdj_d"]

    # 3. RSI (14)，Wilder 平滑。
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1 / 14, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_up / avg_down
    data["rsi14"] = 100 - (100 / (1 + rs))

    kdj_k = data["kdj_k"]
    kdj_d = data["kdj_d"]
    kdj_golden_cross = (kdj_k > kdj_d) & (kdj_k.shift(1) <= kdj_d.shift(1))
    kdj_dead_cross = (kdj_k < kdj_d) & (kdj_k.shift(1) >= kdj_d.shift(1))
    cross_mid_up = (close > data["boll_mid"]) & (
        close.shift(1) <= data["boll_mid"].shift(1)
    )
    cross_mid_down = (close < data["boll_mid"]) & (
        close.shift(1) >= data["boll_mid"].shift(1)
    )
    rsi_break_50 = (data["rsi14"] > 50) & (data["rsi14"].shift(1) <= 50)
    volume_surge = data["volume"] > data["volume"].rolling(
        20, min_periods=20
    ).mean() * 1.5

    # 策略一：震荡市高抛低吸（BOLL + KDJ）。
    data["buy_osc"] = (
        (close <= data["boll_low"])
        & kdj_golden_cross
        & (kdj_k < 20)
    ).fillna(False)
    data["sell_osc"] = (
        (close >= data["boll_up"])
        & kdj_dead_cross
        & (kdj_k > 80)
    ).fillna(False)

    # 策略二：趋势突破确认（BOLL + RSI + 放量）。
    data["buy_trend"] = (
        data["is_squeeze"].shift(1, fill_value=False).astype(bool)
        & cross_mid_up
        & rsi_break_50
        & volume_surge
    ).fillna(False).astype(bool)

    # 风控与止盈。
    data["stop_loss"] = (close < data["boll_low"]).fillna(False)
    data["take_profit"] = cross_mid_down.fillna(False)
    return data


class BollKdjRsiStrategy(bt.Strategy):
    """用收盘信号下单，市场单在下一交易日开盘成交。"""

    params = (("initial_capital", 100_000.0),)

    def __init__(self) -> None:
        self.pending_order = None
        self.order_reasons: dict[int, str] = {}
        self.entry_date: str | None = None
        self.entry_price = 0.0
        self.entry_cash = 0.0
        self.completed_trades: list[dict[str, Any]] = []
        self.entry_events: list[tuple[str, str, float]] = []
        self.exit_events: list[tuple[str, str, float]] = []
        self.equity_curve: list[float] = []

    def next(self) -> None:
        self.equity_curve.append(float(self.broker.getvalue()))
        if self.pending_order is not None:
            return

        position_size = abs(float(self.position.size))
        if len(self) == self.data.buflen():
            return
        if position_size and (
            bool(self.data.is_suspended[0])
            or bool(self.data.is_limit_down[0])
        ):
            return
        if not position_size:
            if len(self) < self.data.buflen() - 1 and (
                bool(self.data.buy_osc[0]) or bool(self.data.buy_trend[0])
            ) and not bool(self.data.is_suspended[0]) and not bool(self.data.is_limit_up[0]):
                price = float(self.data.close[0])
                budget = float(self.broker.getcash())
                shares = math.floor(
                    budget / (price * (1 + SLIPPAGE_RATE + COMMISSION_RATE))
                    / LOT_SIZE
                ) * LOT_SIZE
                if shares:
                    reason = "buy_trend" if bool(self.data.buy_trend[0]) else "buy_osc"
                    self._submit(self.buy(size=shares), reason)
            return

        if self.entry_date == bt.num2date(self.data.datetime[0]).date().isoformat():
            return

        if bool(self.data.stop_loss[0]):
            self._submit(self.close(), "stop_loss")
            return
        if bool(self.data.sell_osc[0]):
            self._submit(self.close(), "take_profit")
            return
        if self.entry_date is not None and bool(self.data.take_profit[0]):
            self._submit(self.close(), "take_profit")
            return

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
            self.entry_events.append((dt, reason, self.entry_price))
            self.entry_cash = value + commission
            return

        if self.entry_date is None:
            self.exit_events.append((dt, reason, float(order.executed.price)))
            return

        pnl = value - commission - self.entry_cash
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
        self.entry_price = 0.0
        self.entry_cash = 0.0

    def _submit(self, order: bt.Order, reason: str) -> None:
        self.pending_order = order
        self.order_reasons[order.ref] = reason


class BollKdjRsiPandasData(bt.feeds.PandasData):
    lines = (
        "buy_osc",
        "buy_trend",
        "sell_osc",
        "stop_loss",
        "take_profit",
        "boll_mid",
        "boll_up",
        "boll_low",
        "is_suspended",
        "is_limit_up",
        "is_limit_down",
    )
    params = (
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", -1),
        ("buy_osc", "buy_osc"),
        ("buy_trend", "buy_trend"),
        ("sell_osc", "sell_osc"),
        ("stop_loss", "stop_loss"),
        ("take_profit", "take_profit"),
        ("boll_mid", "boll_mid"),
        ("boll_up", "boll_up"),
        ("boll_low", "boll_low"),
        ("is_suspended", "_is_suspended"),
        ("is_limit_up", "_is_limit_up"),
        ("is_limit_down", "_is_limit_down"),
    )


def backtest_boll_kdj_rsi(
    bars: pd.DataFrame,
    initial_capital: float = 100_000,
    position_quantity: int = 0,
    cost_price: float | None = None,
) -> dict[str, Any]:
    """Run the long-only BOLL + KDJ + RSI strategy on an OHLCV DataFrame."""
    _ = cost_price
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number")
    if position_quantity < 0:
        raise ValueError("position_quantity must not be negative")

    data = add_boll_kdj_rsi_indicators(bars)
    if len(data) < 30:
        raise ValueError(f"Insufficient history: got {len(data)} rows; need at least 30")
    data = prepare_execution_bars(data)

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
    cerebro.adddata(BollKdjRsiPandasData(dataname=feed_frame))
    cerebro.addstrategy(BollKdjRsiStrategy, initial_capital=initial_capital)
    strategies = cerebro.run()
    strategy: BollKdjRsiStrategy = strategies[0]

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
            pnl = final_proceeds - strategy.entry_cash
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
            "mb": _finite_or_none(row["boll_mid"]),
            "ub": _finite_or_none(row["boll_up"]),
            "lb": _finite_or_none(row["boll_low"]),
            "buy": _date_key(row["trade_date"]) in buy_prices,
            "sell": _date_key(row["trade_date"]) in sell_prices,
            "buy_price": _finite_or_none(buy_prices.get(_date_key(row["trade_date"]))),
            "sell_price": _finite_or_none(sell_prices.get(_date_key(row["trade_date"]))),
        }
        for _, row in data.iterrows()
    ]

    return {
        "strategy": "boll_kdj_rsi",
        "entry_rule": (
            "震荡买点：收盘触及布林下轨 + KDJ金叉且K<20；"
            "趋势买点：布林收口后收盘上穿中轨 + RSI上穿50 + 成交量放大至20日均量1.5倍"
        ),
        "exit_rule": "跌破布林下轨止损；触及上轨且KDJ死叉止盈；收盘跌破中轨止盈",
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
        "today_advice": _boll_kdj_rsi_today_advice(data, position_quantity),
        "start_date": _date_key(data.iloc[0]["trade_date"]),
        "end_date": _date_key(data.iloc[-1]["trade_date"]),
        "trades": trades,
        "chart_data": chart_data,
    }


def _boll_kdj_rsi_today_advice(
    data: pd.DataFrame, position_quantity: int
) -> dict[str, Any]:
    latest = data.iloc[-1]
    signal_date = _date_key(latest["trade_date"])
    execution = "下一交易日开盘"
    close = float(latest["close"])
    mid = float(latest["boll_mid"])
    up = float(latest["boll_up"])
    low = float(latest["boll_low"])
    k = float(latest["kdj_k"])
    d = float(latest["kdj_d"])
    rsi = float(latest["rsi14"])
    volume = float(latest["volume"])
    volume_ma = float(data["volume"].rolling(20, min_periods=20).mean().iloc[-1])

    buy_osc = bool(latest["buy_osc"])
    buy_trend = bool(latest["buy_trend"])
    sell_osc = bool(latest["sell_osc"])
    stop_loss = bool(latest["stop_loss"])
    take_profit = bool(latest["take_profit"])

    checks = [
        {
            "name": "A 震荡买点：布林下轨 + KDJ金叉",
            "passed": buy_osc,
            "description": (
                f"收盘{close:.3f}，下轨{low:.3f}，K {k:.1f}，D {d:.1f}；"
                "需收盘≤下轨、K上穿D且K<20"
            ),
        },
        {
            "name": "B 趋势买点：收口 + 中轨突破 + RSI上穿50 + 放量",
            "passed": buy_trend,
            "description": (
                f"中轨{mid:.3f}，RSI {rsi:.1f}，成交量{volume:,.0f}，"
                f"20日均量{volume_ma:,.0f}；需前一日收口、收盘上穿中轨、"
                "RSI上穿50且成交量达到均量1.5倍"
            ),
        },
        {
            "name": "C 止损：跌破布林下轨",
            "passed": stop_loss,
            "description": f"收盘{close:.3f}，下轨{low:.3f}；跌破下轨触发止损",
        },
        {
            "name": "D 止盈：上轨KDJ死叉 / 跌破中轨",
            "passed": sell_osc or take_profit,
            "description": (
                f"上轨{up:.3f}，中轨{mid:.3f}；"
                "触及上轨且K下穿D，或收盘跌破中轨触发止盈"
            ),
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
        if buy_osc:
            return advice(
                "buy",
                "震荡买入信号",
                "布林下轨获支撑且KDJ金叉，策略信号在下一交易日开盘评估买入。",
            )
        if buy_trend:
            return advice(
                "buy",
                "趋势突破买入信号",
                "布林收口后突破中轨、RSI上穿50且放量，策略信号在下一交易日开盘评估买入。",
            )
        return advice("wait", "暂不建议开仓", "最新日线未满足震荡或趋势买入条件。")

    if stop_loss:
        return advice(
            "sell",
            "策略止损信号",
            "收盘跌破布林下轨，策略信号建议退出持仓。",
            position_quantity,
        )
    if sell_osc:
        return advice(
            "sell",
            "策略止盈信号",
            "触及布林上轨且KDJ死叉，策略信号建议退出持仓。",
            position_quantity,
        )
    if take_profit:
        return advice(
            "sell",
            "策略止盈信号",
            "收盘跌破布林中轨，策略信号建议退出持仓。",
            position_quantity,
        )
    return advice("hold", "暂持有并观察", "最新日线未触发策略止盈或止损条件。")


def _finite_or_none(value: object | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return round(number, 4) if math.isfinite(number) else None


def _date_key(value: object) -> str:
    return pd.Timestamp(value).date().isoformat()
