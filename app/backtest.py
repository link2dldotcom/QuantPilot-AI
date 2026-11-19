import math

import pandas as pd

from app.indicators import add_indicators
from app.scoring import score_latest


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
    data = _prepare_backtest_data(bars, minimum_history_days)
    scores = _calculate_historical_scores(data, minimum_history_days)

    cash = float(initial_capital)
    shares = 0.0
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
            entry_cash = cash
            shares = cash / (entry_price * (1 + cost_rate))
            entry_date = row["trade_date"]
            cash = 0.0
        elif pending_action == "sell":
            exit_price = float(row["open"])
            if exit_price <= 0:
                raise ValueError("Backtest open prices must be positive")
            proceeds = shares * exit_price * (1 - cost_rate)
            trades.append(
                _completed_trade(
                    entry_date, row["trade_date"], entry_price, exit_price,
                    entry_cash, proceeds, "score_below_exit_threshold",
                )
            )
            cash = proceeds
            shares = 0.0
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
        if shares == 0 and score >= entry_score_threshold:
            pending_action = "buy"
        elif shares > 0 and score < exit_score_threshold:
            pending_action = "sell"

    if shares > 0:
        last_row = data.iloc[-1]
        exit_price = float(last_row["close"])
        proceeds = shares * exit_price * (1 - cost_rate)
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

    return {
        "strategy": "score_threshold",
        "entry_rule": f"score >= {entry_score_threshold}",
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
        "start_date": str(data.iloc[0]["trade_date"]),
        "end_date": str(data.iloc[-1]["trade_date"]),
        "trades": trades,
    }


def recommend_backtest_conditions(
    bars: pd.DataFrame,
    initial_capital: float = 100_000,
    cost_rate: float = 0.001,
    minimum_history_days: int = 60,
) -> dict:
    """Find integer score thresholds maximizing ending equity in the given history."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number")
    if not math.isfinite(cost_rate) or not 0 <= cost_rate < 1:
        raise ValueError("cost_rate must be finite and between 0 and 1")

    data = _prepare_backtest_data(bars, minimum_history_days)
    scores = _calculate_historical_scores(data, minimum_history_days)
    open_prices = data["open"].tolist()
    close_prices = data["close"].tolist()

    best_rank = None
    best_entry_threshold = None
    best_exit_threshold = None
    best_ending_equity = None
    tested_combinations = 0

    for entry_threshold in range(1, 101):
        for exit_threshold in range(entry_threshold):
            ending_equity, trade_count = _ending_equity_for_thresholds(
                scores,
                open_prices,
                close_prices,
                initial_capital,
                cost_rate,
                minimum_history_days,
                entry_threshold,
                exit_threshold,
            )
            rank = (
                ending_equity,
                -trade_count,
                entry_threshold,
                -exit_threshold,
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_entry_threshold = entry_threshold
                best_exit_threshold = exit_threshold
                best_ending_equity = ending_equity
            tested_combinations += 1

    return {
        "entry_score_threshold": best_entry_threshold,
        "exit_score_threshold": best_exit_threshold,
        "tested_combinations": tested_combinations,
        "estimated_total_return_pct": round(
            (best_ending_equity / initial_capital - 1) * 100, 4
        ),
    }


def _ending_equity_for_thresholds(
    scores: list[float | None],
    open_prices: list[float],
    close_prices: list[float],
    initial_capital: float,
    cost_rate: float,
    minimum_history_days: int,
    entry_score_threshold: int,
    exit_score_threshold: int,
) -> tuple[float, int]:
    cash = initial_capital
    shares = 0.0
    pending_action = None
    trade_count = 0

    for index, score in enumerate(scores):
        if pending_action == "buy":
            shares = cash / (open_prices[index] * (1 + cost_rate))
            cash = 0.0
        elif pending_action == "sell":
            cash = shares * open_prices[index] * (1 - cost_rate)
            shares = 0.0
            trade_count += 1
        pending_action = None

        if index < minimum_history_days - 1 or index >= len(scores) - 1:
            continue
        if score is None:
            continue
        if shares == 0 and score >= entry_score_threshold:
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
        "entry_date": str(entry_date),
        "exit_date": str(exit_date),
        "entry_price": round(entry_price, 4),
        "exit_price": round(exit_price, 4),
        "pnl": round(pnl, 2),
        "return_pct": round(pnl / invested_capital * 100, 4),
        "exit_reason": exit_reason,
    }
