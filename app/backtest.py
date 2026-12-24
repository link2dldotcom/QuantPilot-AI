import math

import pandas as pd

from app.indicators import add_indicators
from app.market_filter import add_market_buy_filter, market_filter_check
from app.overheat import evaluate_overheat_from_bars
from app.scoring import score_latest
from app.backtest_engine import (
    buy_fill,
    can_execute,
    prepare_execution_bars,
    sell_fill,
)


ENTRY_SCORE = 65
EXIT_SCORE = 50
TRADING_DAYS_PER_YEAR = 252


def _prepare_backtest_data(
    bars: pd.DataFrame,
    minimum_history_days: int,
) -> pd.DataFrame:
    if minimum_history_days < 1:
        raise ValueError("minimum_history_days must be positive")
    if len(bars) < minimum_history_days:
        raise ValueError(
            f"Insufficient history: got {len(bars)} rows; "
            f"need at least {minimum_history_days}"
        )

    required = ("trade_date", "open", "high", "low", "close", "volume")
    missing = [column for column in required if column not in bars.columns]
    if missing:
        raise ValueError(f"Backtest data missing columns: {missing}")
    numeric_columns = ("open", "high", "low", "close", "volume")
    data = bars.copy()
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[list(required)].isna().any().any():
        raise ValueError("Backtest data contains missing dates or OHLCV values")
    if not all(
        math.isfinite(float(value))
        for value in data[list(numeric_columns)].to_numpy().ravel()
    ):
        raise ValueError("Backtest OHLCV values must be finite")

    data = add_indicators(data).reset_index(drop=True)
    if (data[["open", "close"]] <= 0).any().any():
        raise ValueError("Backtest open and close prices must be positive")
    return data


def _calculate_historical_scores(
    data: pd.DataFrame,
    minimum_history_days: int,
) -> list[float | None]:
    scores: list[float | None] = [None] * len(data)
    for index in range(minimum_history_days - 1, len(data) - 1):
        scores[index] = float(
            score_latest(data.iloc[: index + 1])["total_score"]
        )
    return scores


def backtest_bars(
    bars: pd.DataFrame,
    initial_capital: float = 100_000,
    cost_rate: float = 0.001,
    minimum_history_days: int = 60,
    entry_score_threshold: int = ENTRY_SCORE,
    exit_score_threshold: int = EXIT_SCORE,
    position_quantity: int = 0,
    market_index_bars: pd.DataFrame | None = None,
    position_pct: float = 1.0,
) -> dict:
    """Backtest the score-threshold strategy using next-session open fills."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number")
    if not math.isfinite(cost_rate) or not 0 <= cost_rate < 1:
        raise ValueError("cost_rate must be finite and between 0 and 1")
    if not 0 <= entry_score_threshold <= 100:
        raise ValueError("entry_score_threshold must be between 0 and 100")
    if not 0 <= exit_score_threshold <= 100:
        raise ValueError("exit_score_threshold must be between 0 and 100")
    if exit_score_threshold >= entry_score_threshold:
        raise ValueError("exit_score_threshold must be less than entry_score_threshold")
    if position_quantity < 0:
        raise ValueError("position_quantity must not be negative")
    if not math.isfinite(position_pct) or not 0 < position_pct <= 1:
        raise ValueError("position_pct must be between 0 and 1")
    data = add_market_buy_filter(
        _prepare_backtest_data(bars, minimum_history_days),
        market_index_bars,
    )
    data = prepare_execution_bars(data)
    scores = _calculate_historical_scores(data, minimum_history_days)
    latest_score_result = score_latest(data)
    latest_score = float(latest_score_result["total_score"])

    cash = float(initial_capital)
    shares = 0
    entry_cash = 0.0
    entry_price = 0.0
    entry_date = None
    pending_action = None
    trades = []
    equity_curve = []

    for index, row in data.iterrows():
        if pending_action == "buy":
            entry_price = float(row["open"])
            if entry_price <= 0:
                raise ValueError("Backtest open prices must be positive")
            if not can_execute(row, "buy"):
                continue
            shares, entry_price, entry_cost = buy_fill(
                cash,
                entry_price,
                budget_ratio=position_pct,
                buy_commission=cost_rate,
            )
            if shares == 0:
                pending_action = None
                continue
            entry_cash = entry_cost
            entry_date = row["trade_date"]
            cash -= entry_cost
        elif pending_action == "sell":
            exit_price = float(row["open"])
            if exit_price <= 0:
                raise ValueError("Backtest open prices must be positive")
            if not can_execute(row, "sell"):
                continue
            exit_price, proceeds = sell_fill(
                shares,
                exit_price,
                sell_commission=cost_rate,
            )
            trades.append(
                _completed_trade(
                    entry_date, row["trade_date"], entry_price, exit_price,
                    entry_cash, proceeds, "score_below_exit_threshold",
                )
            )
            cash = proceeds
            shares = 0
            entry_cash = 0.0
            entry_price = 0.0
            entry_date = None
        pending_action = None

        equity_curve.append(cash + shares * float(row["close"]))

        if index < minimum_history_days - 1 or index >= len(data) - 1:
            continue
        score = scores[index]
        if score is None:
            continue
        if (
            shares == 0
            and score >= entry_score_threshold
            and bool(row["market_buy_allowed"])
        ):
            pending_action = "buy"
        elif shares > 0 and score < exit_score_threshold:
            pending_action = "sell"

    if shares > 0:
        last_row = data.iloc[-1]
        if can_execute(last_row, "sell"):
            exit_price = float(last_row["close"])
            exit_price, proceeds = sell_fill(
                shares,
                exit_price,
                sell_commission=cost_rate,
            )
            trades.append(
                _completed_trade(
                    entry_date, last_row["trade_date"], entry_price, exit_price,
                    entry_cash, proceeds, "end_of_period",
                )
            )
            cash = proceeds
            equity_curve[-1] = cash

    returns = [trade["return_pct"] for trade in trades]
    winning_returns = [value for value in returns if value > 0]
    losing_returns = [value for value in returns if value < 0]
    win_rate = (
        len(winning_returns) / len(trades) * 100 if trades else None
    )
    profit_loss_ratio = (
        (sum(winning_returns) / len(winning_returns))
        / abs(sum(losing_returns) / len(losing_returns))
        if winning_returns and losing_returns
        else None
    )

    equity = pd.Series(equity_curve, dtype=float)
    drawdown_pct = (equity / equity.cummax() - 1) * 100
    daily_returns = equity.pct_change().dropna()
    daily_volatility = float(daily_returns.std(ddof=1))
    sharpe_ratio = (
        float(daily_returns.mean() / daily_volatility * math.sqrt(TRADING_DAYS_PER_YEAR))
        if len(daily_returns) > 1 and daily_volatility > 0
        else None
    )
    periods = len(data) - 1
    annualized_return = (
        ((cash / initial_capital) ** (TRADING_DAYS_PER_YEAR / periods) - 1) * 100
        if periods > 0
        else 0.0
    )
    buy_prices = {trade["entry_date"]: trade["entry_price"] for trade in trades}
    sell_prices = {trade["exit_date"]: trade["exit_price"] for trade in trades}
    chart_data = [
        {
            "trade_date": _date_key(row["trade_date"]),
            "close": round(float(row["close"]), 4),
            "mb": None,
            "ub": None,
            "lb": None,
            "buy": _date_key(row["trade_date"]) in buy_prices,
            "sell": _date_key(row["trade_date"]) in sell_prices,
            "buy_price": buy_prices.get(_date_key(row["trade_date"])),
            "sell_price": sell_prices.get(_date_key(row["trade_date"])),
        }
        for _, row in data.iterrows()
    ]
    today_advice = _score_today_advice(
        latest_score,
        entry_score_threshold,
        exit_score_threshold,
        position_quantity,
        _date_key(data.iloc[-1]["trade_date"]),
        latest_score_result.get("factor_scores", {}),
        latest_score_result.get("factor_details", {}),
        market_filter_check(data.iloc[-1]),
        overheat=evaluate_overheat_from_bars(data),
    )

    return {
        "strategy": "score_threshold",
        "entry_rule": (
            f"score >= {entry_score_threshold} 且上证综指收盘高于MA20"
            "或当日跌幅小于1.5%"
        ),
        "exit_rule": f"score < {exit_score_threshold}",
        "execution": "next_open",
        "initial_capital": round(initial_capital, 2),
        "ending_equity": round(cash, 2),
        "total_return_pct": round((cash / initial_capital - 1) * 100, 4),
        "annualized_return_pct": round(annualized_return, 4),
        "max_drawdown_pct": round(float(drawdown_pct.min()), 4),
        "sharpe_ratio": (
            None if sharpe_ratio is None else round(sharpe_ratio, 4)
        ),
        "win_rate_pct": None if win_rate is None else round(win_rate, 4),
        "profit_loss_ratio": (
            None if profit_loss_ratio is None else round(profit_loss_ratio, 4)
        ),
        "trade_count": len(trades),
        "winning_trades": len(winning_returns),
        "losing_trades": len(losing_returns),
        "cost_per_side_pct": round(cost_rate * 100, 4),
        "start_date": _date_key(data.iloc[0]["trade_date"]),
        "end_date": _date_key(data.iloc[-1]["trade_date"]),
        "trades": trades,
        "chart_data": chart_data,
        "latest_score": latest_score,
        "today_advice": today_advice,
    }


def recommend_backtest_conditions(
    bars: pd.DataFrame,
    initial_capital: float = 100_000,
    cost_rate: float = 0.001,
    minimum_history_days: int = 60,
    market_index_bars: pd.DataFrame | None = None,
) -> dict:
    """Return conservative defaults instead of in-sample threshold optimization."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number")
    if not math.isfinite(cost_rate) or not 0 <= cost_rate < 1:
        raise ValueError("cost_rate must be finite and between 0 and 1")

    entry_score_threshold = ENTRY_SCORE
    exit_score_threshold = EXIT_SCORE
    result = backtest_bars(
        bars,
        initial_capital=initial_capital,
        cost_rate=cost_rate,
        minimum_history_days=minimum_history_days,
        entry_score_threshold=entry_score_threshold,
        exit_score_threshold=exit_score_threshold,
        market_index_bars=market_index_bars,
    )
    return {
        "entry_score_threshold": entry_score_threshold,
        "exit_score_threshold": exit_score_threshold,
        "tested_combinations": 0,
        "estimated_total_return_pct": result["total_return_pct"],
        "method": "fixed_defaults_no_in_sample_optimization",
        "warning": "未进行历史区间最优阈值搜索，需通过独立样本外或Walk-forward验证。",
    }


def _ending_equity_for_thresholds(
    scores: list[float | None],
    open_prices: list[float],
    close_prices: list[float],
    market_buy_allowed: list[bool],
    initial_capital: float,
    cost_rate: float,
    minimum_history_days: int,
    entry_score_threshold: int,
    exit_score_threshold: int,
) -> tuple[float, int]:
    cash = initial_capital
    shares = 0
    pending_action = None
    trade_count = 0

    for index, score in enumerate(scores):
        if pending_action == "buy":
            shares = int(
                cash
                // (open_prices[index] * (1 + cost_rate) * 100)
            ) * 100
            if shares > 0:
                cash -= shares * open_prices[index] * (1 + cost_rate)
        elif pending_action == "sell":
            cash = shares * open_prices[index] * (1 - cost_rate)
            shares = 0
            trade_count += 1
        pending_action = None

        if index < minimum_history_days - 1 or index >= len(scores) - 1:
            continue
        if score is None:
            continue
        if (
            shares == 0
            and score >= entry_score_threshold
            and market_buy_allowed[index]
        ):
            pending_action = "buy"
        elif shares > 0 and score < exit_score_threshold:
            pending_action = "sell"

    if shares > 0:
        cash = shares * close_prices[-1] * (1 - cost_rate)
        trade_count += 1
    return cash, trade_count


def _completed_trade(
    entry_date,
    exit_date,
    entry_price: float,
    exit_price: float,
    invested_capital: float,
    proceeds: float,
    exit_reason: str,
) -> dict:
    pnl = proceeds - invested_capital
    return {
        "entry_date": _date_key(entry_date),
        "exit_date": _date_key(exit_date),
        "entry_price": round(entry_price, 4),
        "exit_price": round(exit_price, 4),
        "pnl": round(pnl, 2),
        "return_pct": round(pnl / invested_capital * 100, 4),
        "exit_reason": exit_reason,
    }


def _date_key(value) -> str:
    return str(pd.Timestamp(value).date())


def _score_today_advice(
    score: float,
    entry_threshold: int,
    exit_threshold: int,
    position_quantity: int,
    signal_date: str,
    factor_scores: dict[str, float],
    factor_details: dict[str, str],
    market_check: dict,
    overheat: dict | None = None,
) -> dict:
    if position_quantity > 0 and score < exit_threshold:
        action, title = "sell", "评分触发卖出"
        quantity = position_quantity
    elif position_quantity > 0:
        action, title = "hold", "评分未触发卖出"
        quantity = 0
    elif score >= entry_threshold and market_check["passed"]:
        action, title = "buy", "评分触发买入"
        quantity = 0
    elif score >= entry_threshold:
        action, title = "wait", "大盘过滤未通过，暂停买入"
        quantity = 0
    else:
        action, title = "wait", "暂不建议开仓"
        quantity = 0

    overheat_note = ""
    if action == "buy" and overheat and overheat.get("overheated"):
        action, title, quantity = "wait", "过热过滤·观察不买入", 0
        overheat_note = "过热过滤：" + "；".join(overheat["hits"]) + "，短线透支。"

    factor_labels = {
        "trend": "趋势（权重25%）",
        "volume_price": "量价（权重20%）",
        "turnover": "换手（权重10%）",
        "momentum": "动量（权重15%）",
        "risk": "风险（权重10%）",
        "chip_concentration": "筹码集中度（权重10%）",
        "main_fund_flow": "主力资金（权重10%）",
    }
    checks = [
        {
            "name": label,
            "passed": None,
            "description": (
                f"贡献{factor_scores[key]:.1f}分；{factor_details[key]}"
                if key in factor_scores
                else factor_details.get(key, "暂无该因子明细")
            ),
        }
        for key, label in factor_labels.items()
    ]
    checks.append(market_check)
    holding_description = (
        f"当前持仓{position_quantity}股"
        if position_quantity > 0
        else "当前无持仓"
    )
    if action == "sell":
        detail = (
            f"最新总分{score:.1f}/100，低于卖出阈值{exit_threshold}；"
            f"{holding_description}，策略信号建议评估退出。"
        )
    elif action == "hold":
        detail = (
            f"最新总分{score:.1f}/100，未低于卖出阈值{exit_threshold}；"
            f"{holding_description}，暂未触发策略卖出条件。"
        )
    elif overheat_note:
        detail = (
            f"最新总分{score:.1f}/100，达到买入阈值{entry_threshold}；"
            f"{holding_description}，{overheat_note}按规则降级为观察不买入。"
        )
    elif action == "buy":
        detail = (
            f"最新总分{score:.1f}/100，达到买入阈值{entry_threshold}；"
            f"{holding_description}，信号收盘确认，按策略在下一交易日开盘评估执行。"
        )
    elif score >= entry_threshold:
        detail = (
            f"个股最新总分{score:.1f}/100达到买入阈值{entry_threshold}，"
            "但上证综指未满足市场过滤条件或指数数据不可用，按规则暂停新买入。"
        )
    else:
        detail = (
            f"最新总分{score:.1f}/100，未达到买入阈值{entry_threshold}；"
            f"{holding_description}，继续等待买入条件。"
        )
    return {
        "action": action,
        "title": title,
        "detail": detail,
        "checks": checks,
        "signal_date": signal_date,
        "position_quantity": position_quantity,
        "suggested_quantity": quantity,
        "score": score,
        "entry_threshold": entry_threshold,
        "exit_threshold": exit_threshold,
        "execution": "下一交易日开盘",
    }
