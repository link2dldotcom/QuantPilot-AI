"""本地股票池量比 + 换手率右侧回踩组合回测。"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

CORE_COLUMNS = {
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover_rate",
}

UNIVERSE_COLUMNS = {
    "float_mv",
    "listing_date",
    "is_st",
    "is_delisting",
    "is_suspended",
    "is_limit_up",
    "is_limit_down",
}
FILTER_LABELS = {
    "float_mv": "历史流通市值 30亿–150亿元",
    "listing_date": "上市满180个自然日",
    "is_st": "ST股票过滤",
    "is_delisting": "退市整理期股票过滤",
    "is_suspended": "停牌过滤",
    "is_limit_up": "一字涨停不可买过滤",
    "is_limit_down": "一字跌停不可交易过滤",
}
INITIAL_STOP_PCT = 0.06
BREAKEVEN_TRIGGER_PCT = 0.10
BREAKEVEN_STOP_PCT = 0.005
TAKE_PROFIT_PCT = 0.18
MAX_HOLDINGS = 5
MAX_POSITION_PCT = 0.20
LOT_SIZE = 100
BUY_COMMISSION = 0.00025
SELL_COMMISSION = 0.00025
SELL_STAMP_TAX = 0.0005
SLIPPAGE = 0.001


def prepare_daily_data(
    bars: pd.DataFrame,
    *,
    allow_missing_universe_fields: bool = False,
) -> pd.DataFrame:
    """校验日线字段并计算指标；可选跳过缺失的点时股票池过滤字段。"""
    available_columns = set(bars.columns)
    missing_core = CORE_COLUMNS - available_columns
    missing_universe = UNIVERSE_COLUMNS - available_columns
    if missing_core or (missing_universe and not allow_missing_universe_fields):
        missing = sorted(missing_core | missing_universe)
        raise ValueError(f"日线数据缺少必需字段: {missing}")
    if bars.empty:
        raise ValueError("日线数据不能为空")

    present_columns = CORE_COLUMNS | (UNIVERSE_COLUMNS & available_columns)
    data = bars.loc[:, sorted(present_columns)].copy()
    skipped_filters = [
        FILTER_LABELS[column]
        for column in sorted(missing_universe)
    ]
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    if data["date"].isna().any():
        raise ValueError("date 必须是有效日期")
    if "listing_date" in available_columns:
        data["listing_date"] = pd.to_datetime(
            data["listing_date"], errors="coerce"
        ).dt.normalize()
        if data["listing_date"].isna().any():
            raise ValueError("listing_date 必须是有效日期")
    else:
        data["listing_date"] = pd.NaT
    data["code"] = data["code"].astype("string").str.strip()
    if data["code"].isna().any() or data["code"].eq("").any():
        raise ValueError("code 不能为空")

    numeric_columns = ("open", "high", "low", "close", "volume", "turnover_rate")
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[list(numeric_columns)].isna().any().any():
        raise ValueError("本地 OHLCV 和 turnover_rate 必须是有效数字")
    if "float_mv" in available_columns:
        data["float_mv"] = pd.to_numeric(data["float_mv"], errors="coerce")
        if data["float_mv"].isna().any():
            raise ValueError("float_mv 必须是有效数字")
    else:
        data["float_mv"] = np.nan
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("价格必须大于 0")
    if "float_mv" in available_columns and (data["float_mv"] <= 0).any():
        raise ValueError("float_mv 必须大于 0")
    if (data[["volume", "turnover_rate"]] < 0).any().any():
        raise ValueError("volume 和 turnover_rate 不能为负数")
    if (data["high"] < data["low"]).any():
        raise ValueError("high 不能小于 low")

    for column in (
        "is_st", "is_delisting", "is_suspended", "is_limit_up", "is_limit_down",
    ):
        if column in available_columns:
            data[column] = _parse_boolean_column(data[column], column)
        else:
            data[column] = False

    data = data.sort_values(["code", "date"]).reset_index(drop=True)
    if data.duplicated(["code", "date"]).any():
        raise ValueError("同一 code/date 只能有一条日线记录")

    grouped = data.groupby("code", sort=False)
    data["prev_close"] = grouped["close"].shift(1)
    data["daily_return"] = data["close"] / data["prev_close"] - 1
    data["prev5_avg_volume"] = grouped["volume"].transform(
        lambda values: values.shift(1).rolling(5, min_periods=5).mean()
    )
    data["volume_ratio"] = data["volume"] / data["prev5_avg_volume"].replace(0, np.nan)
    for window in (10, 20, 60):
        data[f"ma{window}"] = grouped["close"].transform(
            lambda values, period=window: values.rolling(period, min_periods=period).mean()
        )
    data["ma20_prev"] = data.groupby("code", sort=False)["ma20"].shift(1)
    day_range = (data["high"] - data["low"]).replace(0, np.nan)
    candle_top = data[["open", "close"]].max(axis=1)
    data["upper_shadow_ratio"] = (
        (data["high"] - candle_top) / day_range
    ).fillna(0).clip(lower=0, upper=1)
    data["one_price_bar"] = np.isclose(
        data[["open", "high", "low", "close"]].to_numpy(dtype=float),
        data["close"].to_numpy(dtype=float)[:, None],
        rtol=0,
        atol=1e-8,
    ).all(axis=1)
    data["locked_limit_up"] = data["is_limit_up"] & data["one_price_bar"]
    data["locked_limit_down"] = data["is_limit_down"] & data["one_price_bar"]
    eligible = pd.Series(True, index=data.index)
    for column in ("is_st", "is_delisting", "is_suspended"):
        if column in available_columns:
            eligible &= ~data[column]
    if "is_limit_up" in available_columns:
        eligible &= ~data["locked_limit_up"]
    if "is_limit_down" in available_columns:
        eligible &= ~data["locked_limit_down"]
    if "listing_date" in available_columns:
        eligible &= (data["date"] - data["listing_date"]).dt.days >= 180
    if "float_mv" in available_columns:
        eligible &= data["float_mv"].between(
            3_000_000_000, 15_000_000_000, inclusive="both"
        )
    data["eligible"] = eligible
    data.attrs["skipped_filters"] = skipped_filters
    return data


def backtest_volume_pullback(
    bars: pd.DataFrame,
    *,
    initial_capital: float = 1_000_000,
    trade_start_date: date | str | None = None,
    allow_missing_universe_fields: bool = False,
) -> dict[str, Any]:
    """按收盘信号和 T+1 执行规则回测多股组合。"""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital 必须是有限正数")
    data = prepare_daily_data(
        bars,
        allow_missing_universe_fields=allow_missing_universe_fields,
    )
    skipped_filters = data.attrs["skipped_filters"]
    evaluation_start = (
        pd.Timestamp(trade_start_date).normalize()
        if trade_start_date is not None
        else None
    )
    calendar = list(pd.Index(data["date"].drop_duplicates()).sort_values())
    if evaluation_start is not None and not any(day >= evaluation_start for day in calendar):
        raise ValueError("回测开始日期晚于行情数据范围")
    calendar_index = {day: index for index, day in enumerate(calendar)}
    by_code: dict[str, list[dict[str, Any]]] = {
        str(code): group.to_dict("records")
        for code, group in data.groupby("code", sort=False)
    }
    rows_by_code_date = {
        (row["code"], row["date"]): row
        for row in data.to_dict("records")
    }
    entries_by_date, setup_count = _find_entry_signals(by_code, calendar_index)
    if evaluation_start is not None:
        entries_by_date = {
            day: candidates
            for day, candidates in entries_by_date.items()
            if day >= evaluation_start
        }
        setup_count = sum(len(candidates) for candidates in entries_by_date.values())

    cash = float(initial_capital)
    positions: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    signal_log: list[dict[str, Any]] = []

    for day in calendar:
        if evaluation_start is not None and day < evaluation_start:
            continue
        day_index = calendar_index[day]
        exited_today: set[str] = set()

        for code in list(positions):
            position = positions.get(code)
            row = rows_by_code_date.get((code, day))
            if position is None or row is None:
                continue
            if row["is_suspended"]:
                continue
            high_price = float(row["high"])
            if not position["breakeven_active"] and high_price >= position["buy_price"] * (1 + BREAKEVEN_TRIGGER_PCT):
                position["breakeven_active"] = True
            position["last_close"] = float(row["close"])
            position["highest"] = max(position.get("highest", row["close"]), float(row["high"]))

            pending_reason = position.get("pending_exit")
            if pending_reason:
                if row["locked_limit_down"]:
                    continue
                cash, trade = _close_position(
                    position, day, float(row["open"]), pending_reason, "open"
                )
                trades.append(trade)
                del positions[code]
                exited_today.add(code)
                continue

            stop_price = (
                position["buy_price"] * (1 + BREAKEVEN_STOP_PCT)
                if position["breakeven_active"]
                else position["buy_price"] * (1 - INITIAL_STOP_PCT)
            )
            open_price = float(row["open"])
            low_price = float(row["low"])
            high_price = float(row["high"])
            close_reason: str | None = None
            reference_exit: float | None = None
            exit_mode = "trigger"

            if open_price <= stop_price:
                close_reason = "保本止损" if position["breakeven_active"] else "硬止损"
                reference_exit = open_price
                exit_mode = "open"
            elif open_price >= position["target_price"]:
                close_reason = "目标止盈18%"
                reference_exit = open_price
                exit_mode = "open"
            elif low_price <= stop_price:
                close_reason = "保本止损" if position["breakeven_active"] else "硬止损"
                reference_exit = stop_price
            elif high_price >= position["target_price"]:
                close_reason = "目标止盈18%"
                reference_exit = position["target_price"]

            if close_reason is not None and reference_exit is not None:
                if row["locked_limit_down"]:
                    position["pending_exit"] = close_reason
                    continue
                cash, trade = _close_position(
                    position, day, reference_exit, close_reason, exit_mode
                )
                trades.append(trade)
                del positions[code]
                exited_today.add(code)
                continue

            if high_price >= position["buy_price"] * (1 + BREAKEVEN_TRIGGER_PCT):
                position["breakeven_active"] = True

            held_sessions = day_index - position["entry_index"]
            if (
                held_sessions >= 5
                and float(row["close"]) < position["buy_price"] * 1.03
            ):
                position["pending_exit"] = "时间止损"
            if _is_extreme_stagnation(row):
                position["pending_exit"] = position.get("pending_exit") or "高位放量滞涨"

        # 兜底退出：在候选买入之前再次检查持仓，避免被同日状态机分支遗漏。
        for code in list(positions):
            position = positions.get(code)
            row = rows_by_code_date.get((code, day))
            if position is None or row is None or code in exited_today:
                continue
            if row["is_suspended"]:
                continue
            open_price = float(row["open"])
            low_price = float(row["low"])
            high_price = float(row["high"])
            if not position["breakeven_active"] and high_price >= position["buy_price"] * (1 + BREAKEVEN_TRIGGER_PCT):
                position["breakeven_active"] = True
            stop_price = (
                position["buy_price"] * (1 + BREAKEVEN_STOP_PCT)
                if position["breakeven_active"]
                else position["buy_price"] * (1 - INITIAL_STOP_PCT)
            )
            fallback_reason = None
            fallback_price = None
            fallback_mode = "trigger"
            if open_price <= stop_price:
                fallback_reason = "保本止损" if position["breakeven_active"] else "硬止损"
                fallback_price = open_price
                fallback_mode = "open"
            elif low_price <= stop_price:
                fallback_reason = "保本止损" if position["breakeven_active"] else "硬止损"
                fallback_price = stop_price
            elif open_price >= position["target_price"]:
                fallback_reason = "目标止盈18%"
                fallback_price = open_price
                fallback_mode = "open"
            elif high_price >= position["target_price"]:
                fallback_reason = "目标止盈18%"
                fallback_price = position["target_price"]
            if fallback_reason is not None and fallback_price is not None:
                if not row["locked_limit_down"]:
                    cash, trade = _close_position(
                        position,
                        day,
                        fallback_price,
                        fallback_reason,
                        fallback_mode,
                    )
                    trades.append(trade)
                    del positions[code]
                    exited_today.add(code)

        candidates = sorted(
            entries_by_date.get(day, []),
            key=lambda item: (-item["strength"], item["code"]),
        )
        for candidate in candidates:
            code = candidate["code"]
            row = rows_by_code_date[(code, day)]
            if (
                code in positions
                or code in exited_today
                or row["is_suspended"]
                or row["locked_limit_up"]
                or row["locked_limit_down"]
                or len(positions) >= MAX_HOLDINGS
            ):
                continue

            marked_equity = _mark_to_market(cash, positions)
            budget = min(cash, marked_equity * MAX_POSITION_PCT, 200_000)
            buy_price = float(row["open"]) * (1 + SLIPPAGE)
            quantity = int(
                budget / (buy_price * (1 + BUY_COMMISSION) * LOT_SIZE)
            ) * LOT_SIZE
            while quantity > 0 and quantity * buy_price * (1 + BUY_COMMISSION) > budget:
                quantity -= LOT_SIZE
            if quantity <= 0:
                continue
            entry_cost = quantity * buy_price * (1 + BUY_COMMISSION)
            cash -= entry_cost
            positions[code] = {
                "code": code,
                "entry_date": day,
                "entry_index": day_index,
                "buy_price": buy_price,
                "entry_cost": entry_cost,
                "quantity": quantity,
                "target_price": buy_price * (1 + TAKE_PROFIT_PCT),
                "breakeven_active": False,
                "pending_exit": None,
                "last_close": float(row["close"]),
                "highest": float(row["high"]),
                "start_date": candidate["start_date"],
                "start_return_pct": candidate["start_return_pct"] * 100,
                "start_volume_ratio": candidate["start_volume_ratio"],
                "strength": candidate["strength"],
            }
            position = positions[code]
            if float(row["high"]) >= buy_price * (1 + BREAKEVEN_TRIGGER_PCT):
                position["breakeven_active"] = True
            if _is_extreme_stagnation(row):
                position["pending_exit"] = "高位放量滞涨"
            stop_price = buy_price * (1 - INITIAL_STOP_PCT)
            same_day_exit_reason = None
            same_day_exit_price = None
            if float(row["open"]) <= stop_price:
                same_day_exit_reason = "硬止损"
                same_day_exit_price = float(row["open"])
            elif float(row["low"]) <= stop_price:
                same_day_exit_reason = "硬止损"
                same_day_exit_price = stop_price
            elif float(row["open"]) >= position["target_price"]:
                same_day_exit_reason = "目标止盈18%"
                same_day_exit_price = float(row["open"])
            elif float(row["high"]) >= position["target_price"]:
                same_day_exit_reason = "目标止盈18%"
                same_day_exit_price = position["target_price"]
            if same_day_exit_reason is not None and same_day_exit_price is not None:
                if not row["locked_limit_down"]:
                    cash, trade = _close_position(
                        position,
                        day,
                        same_day_exit_price,
                        same_day_exit_reason,
                        "open" if same_day_exit_price == float(row["open"]) else "trigger",
                    )
                    trades.append(trade)
                    del positions[code]
                    exited_today.add(code)
            if code not in exited_today:
                signal_log.append({
                    "date": day.date().isoformat(),
                    "code": code,
                    "action": "buy",
                    "price": round(buy_price, 4),
                    "reason": "T+2次日开盘确认转强",
                })

        equity_curve.append({
            "date": day.date().isoformat(),
            "equity": round(_mark_to_market(cash, positions), 2),
        })

    # 回测结束前收口：只对已触发但主退出分支未成交的持仓做确定性兜底。
    if calendar:
        final_day = calendar[-1]
        final_row_by_code = {
            code: rows_by_code_date.get((code, final_day))
            for code in list(positions)
        }
        for code in list(positions):
            position = positions[code]
            row = final_row_by_code.get(code)
            if row is None:
                continue
            if not position["breakeven_active"] and position["highest"] >= position["buy_price"] * (1 + BREAKEVEN_TRIGGER_PCT):
                position["breakeven_active"] = True
            reason = None
            exit_price = None
            exit_mode = "trigger"
            if position["breakeven_active"]:
                stop_price = position["buy_price"] * (1 + BREAKEVEN_STOP_PCT)
            else:
                stop_price = position["buy_price"] * (1 - INITIAL_STOP_PCT)
            if position["highest"] >= position["target_price"]:
                reason = "目标止盈18%"
                exit_price = position["target_price"]
            elif position["breakeven_active"] and float(row["close"]) <= position["buy_price"] * (1 + BREAKEVEN_STOP_PCT):
                reason = "保本止损"
                exit_price = float(row["close"])
                exit_mode = "trigger"
            elif float(row["low"]) <= stop_price:
                reason = "保本止损" if position["breakeven_active"] else "硬止损"
                exit_price = stop_price
            elif position.get("pending_exit"):
                reason = position["pending_exit"]
                exit_price = float(row["open"])
                exit_mode = "open"
            if reason is not None and exit_price is not None:
                if not row["locked_limit_down"]:
                    cash, trade = _close_position(
                        position,
                        final_day,
                        exit_price,
                        reason,
                        exit_mode,
                    )
                    trades.append(trade)
                    del positions[code]

    metrics = _performance_metrics(initial_capital, equity_curve, trades)
    open_positions = [
        {
            "code": code,
            "entry_date": position["entry_date"].date().isoformat(),
            "buy_price": round(position["buy_price"], 4),
            "quantity": position["quantity"],
            "pending_exit": position["pending_exit"],
            "unrealized_pnl": round(_position_liquidation_value(position) - position["entry_cost"], 2),
        }
        for code, position in sorted(positions.items())
    ]
    return {
        "strategy": "right_side_volume_turnover_pullback",
        "initial_capital": round(initial_capital, 2),
        "ending_equity": equity_curve[-1]["equity"],
        "total_return_pct": round(
            (equity_curve[-1]["equity"] / initial_capital - 1) * 100,
            2,
        ),
        "trade_count": len(trades),
        "signal_count": setup_count,
        "skipped_filters": skipped_filters,
        "open_positions": open_positions,
        "trades": trades,
        "signal_log": signal_log,
        "equity_curve": equity_curve,
        **metrics,
        "assumptions": {
            "entry": "T+1收盘确认后按收盘价买入，计入单边0.1%滑点",
            "stop": "开盘跳空越过止损按开盘价，否则按止损价；卖出受跌停一字板限制",
            "breakeven": "当日最高价触发10%后，从下一交易日启用买入价+0.5%保护线",
            "time_stop": "第5个非买入持有交易日收盘未达+3%，下一可交易日开盘卖出",
            "profit_target": "达到+18%全额止盈；同日止损与目标均触及时优先按止损处理",
            "upper_shadow": "上影线占当日振幅至少50%视为长上影线",
            "equity": "每日按收盘价标记，并扣除假设立即平仓的卖出滑点及费用",
        },
    }


def screen_volume_pullback_candidates(bars: pd.DataFrame) -> dict[str, Any]:
    """Return confirmed buy signals and unconfirmed pullback setups for the latest date."""
    missing_core = CORE_COLUMNS - set(bars.columns)
    if missing_core:
        raise ValueError(f"日线数据缺少必需字段: {sorted(missing_core)}")
    data = prepare_daily_data(
        bars.loc[:, sorted(CORE_COLUMNS)],
        allow_missing_universe_fields=True,
    )
    calendar = list(pd.Index(data["date"].drop_duplicates()).sort_values())
    calendar_index = {day: index for index, day in enumerate(calendar)}
    by_code: dict[str, list[dict[str, Any]]] = {
        str(code): group.to_dict("records")
        for code, group in data.groupby("code", sort=False)
    }
    entries_by_date, _ = _find_entry_signals(by_code, calendar_index)
    latest_date = calendar[-1]
    buyable = entries_by_date.get(latest_date, [])
    for candidate in buyable:
        candidate["status"] = "buyable"
    buyable_codes = {candidate["code"] for candidate in buyable}
    watch = []
    for code, rows in by_code.items():
        if rows[-1]["date"] != latest_date or code in buyable_codes:
            continue
        setup = _find_pullback_setup(rows, len(rows) - 1)
        if setup is not None:
            setup["status"] = "watch"
            watch.append(setup)
    candidates = sorted(
        [*buyable, *watch],
        key=lambda candidate: (candidate["status"] == "buyable", candidate["strength"]),
        reverse=True,
    )
    return {
        "as_of_date": latest_date.date().isoformat(),
        "buyable_count": len(buyable),
        "watch_count": len(watch),
        "candidates": candidates,
    }


def _find_entry_signals(
    by_code: dict[str, list[dict[str, Any]]],
    calendar_index: dict[pd.Timestamp, int],
) -> tuple[dict[pd.Timestamp, list[dict[str, Any]]], int]:
    entries: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    signal_count = 0
    for code, rows in by_code.items():
        for t_index in range(60, len(rows) - 2):
            setup = _find_pullback_setup(rows, t_index)
            next_day = rows[t_index + 1]
            execution_day = rows[t_index + 2]
            if (
                setup is None
                or not next_day["eligible"]
                or not execution_day["eligible"]
                or calendar_index[next_day["date"]] != calendar_index[rows[t_index]["date"]] + 1
                or calendar_index[execution_day["date"]] != calendar_index[next_day["date"]] + 1
            ):
                continue
            if not _is_valid_confirmation(rows[t_index], next_day):
                continue

            candidate = {
                **setup,
                "code": code,
                "signal_date": next_day["date"].date().isoformat(),
                "execution_date": execution_day["date"].date().isoformat(),
                "close": float(execution_day["close"]),
                "turnover_rate": float(execution_day["turnover_rate"]),
                "volume_ratio": float(execution_day["volume_ratio"]),
                "open": float(execution_day["open"]),
            }
            entries.setdefault(execution_day["date"], []).append(candidate)
            signal_count += 1
    return entries, signal_count


def _find_pullback_setup(
    rows: list[dict[str, Any]],
    t_index: int,
) -> dict[str, Any] | None:
    """Return a T-day pullback setup before the T+1 confirmation is known."""
    if t_index < 60 or t_index >= len(rows):
        return None
    today = rows[t_index]
    if (
        not today["eligible"]
        or _number(today["ma20"]) is None
        or _number(today["ma60"]) is None
        or _number(today["ma10"]) is None
        or _number(today["ma20_prev"]) is None
    ):
        return None
    if not (
        today["close"] > today["ma20"]
        and today["ma20"] > today["ma60"]
        and today["ma20"] > today["ma20_prev"]
        and today["low"] <= today["ma10"] * 1.015
        and today["close"] >= today["ma20"] * 0.985
        and 1.5 <= today["turnover_rate"] <= 4.5
        and _number(today["volume_ratio"]) is not None
        and today["volume_ratio"] < 0.85
    ):
        return None

    start_indexes = range(max(0, t_index - 8), t_index - 1)
    valid_starts = [
        start_index
        for start_index in start_indexes
        if _is_valid_start(rows[start_index])
    ]
    if not valid_starts:
        return None
    start_index = valid_starts[-1]
    start = rows[start_index]
    if today["turnover_rate"] >= start["turnover_rate"] * 0.5:
        return None
    highest_since_start = max(row["high"] for row in rows[start_index : t_index + 1])
    drawdown = (highest_since_start - today["close"]) / highest_since_start
    if not 0.04 <= drawdown <= 0.10:
        return None

    start_return = float(start["daily_return"])
    start_ratio = float(start["volume_ratio"])
    return {
        "code": today["code"],
        "start_date": start["date"].date().isoformat(),
        "start_return_pct": start_return,
        "start_volume_ratio": start_ratio,
        "signal_date": today["date"].date().isoformat(),
        "close": float(today["close"]),
        "turnover_rate": float(today["turnover_rate"]),
        "volume_ratio": float(today["volume_ratio"]),
        "pullback_pct": drawdown * 100,
        "strength": (start_return / 0.04 + start_ratio / 1.8) / 2,
    }


def _is_valid_start(row: dict[str, Any]) -> bool:
    return bool(
        row["eligible"]
        and _number(row["daily_return"]) is not None
        and row["daily_return"] >= 0.04
        and row["close"] > row["open"]
        and 5 <= row["turnover_rate"] <= 12
        and _number(row["volume_ratio"]) is not None
        and row["volume_ratio"] >= 1.8
    )


def _is_valid_confirmation(today: dict[str, Any], row: dict[str, Any]) -> bool:
    ratio = _number(row["volume_ratio"])
    return bool(
        row["eligible"]
        and row["close"] > row["open"]
        and row["close"] > today["close"]
        and ratio is not None
        and 1.3 <= ratio <= 2.5
        and 3.5 <= row["turnover_rate"] <= 7.5
    )


def _is_extreme_stagnation(row: dict[str, Any]) -> bool:
    daily_return = _number(row["daily_return"])
    volume_ratio = _number(row["volume_ratio"])
    return bool(
        row["turnover_rate"] > 12
        and volume_ratio is not None
        and volume_ratio > 3.5
        and (
            (daily_return is not None and daily_return < 0.02)
            or row["upper_shadow_ratio"] >= 0.5
        )
    )


def _close_position(
    position: dict[str, Any],
    day: pd.Timestamp,
    reference_price: float,
    reason: str,
    execution_mode: str,
) -> tuple[float, dict[str, Any]]:
    sell_price = reference_price * (1 - SLIPPAGE)
    proceeds = position["quantity"] * sell_price * (
        1 - SELL_COMMISSION - SELL_STAMP_TAX
    )
    pnl = proceeds - position["entry_cost"]
    trade = {
        "code": position["code"],
        "entry_date": position["entry_date"].date().isoformat(),
        "exit_date": day.date().isoformat(),
        "buy_price": round(position["buy_price"], 4),
        "sell_price": round(sell_price, 4),
        "quantity": position["quantity"],
        "pnl": round(pnl, 2),
        "return_pct": round(pnl / position["entry_cost"] * 100, 2),
        "exit_reason": reason,
        "execution": execution_mode,
    }
    return proceeds, trade


def _position_liquidation_value(position: dict[str, Any]) -> float:
    return position["quantity"] * position["last_close"] * (1 - SLIPPAGE) * (
        1 - SELL_COMMISSION - SELL_STAMP_TAX
    )


def _mark_to_market(cash: float, positions: dict[str, dict[str, Any]]) -> float:
    return cash + sum(_position_liquidation_value(position) for position in positions.values())


def _performance_metrics(
    initial_capital: float,
    equity_curve: list[dict[str, Any]],
    trades: list[dict[str, Any]],
) -> dict[str, float | None]:
    equities = np.array([point["equity"] for point in equity_curve], dtype=float)
    returns = np.diff(equities) / equities[:-1] if len(equities) > 1 else np.array([])
    peak = np.maximum.accumulate(np.insert(equities, 0, initial_capital))
    drawdowns = (peak[1:] - equities) / peak[1:] if len(equities) else np.array([])
    ending_equity = float(equities[-1]) if len(equities) else initial_capital
    sessions = max(len(equities) - 1, 0)
    annualized = (
        ((ending_equity / initial_capital) ** (252 / sessions) - 1) * 100
        if sessions and ending_equity > 0
        else 0.0
    )
    sharpe = (
        float(np.mean(returns) / np.std(returns, ddof=1) * math.sqrt(252))
        if len(returns) > 1 and np.std(returns, ddof=1) > 0
        else 0.0
    )
    profits = [trade["pnl"] for trade in trades if trade["pnl"] > 0]
    losses = [-trade["pnl"] for trade in trades if trade["pnl"] < 0]
    gross_profit = sum(profits)
    gross_loss = sum(losses)
    return {
        "annualized_return_pct": round(annualized, 2),
        "max_drawdown_pct": round(float(drawdowns.max()) * 100, 2) if len(drawdowns) else 0.0,
        "sharpe_ratio": round(sharpe, 3),
        "win_rate_pct": round(len(profits) / len(trades) * 100, 2) if trades else None,
        "profit_loss_ratio": (
            round((gross_profit / len(profits)) / (gross_loss / len(losses)), 3)
            if profits and losses
            else None
        ),
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss else None,
    }


def _parse_boolean_column(values: pd.Series, name: str) -> pd.Series:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "1.0": True,
        "0.0": False,
        "是": True,
        "否": False,
    }

    def parse(value: Any) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        key = str(value).strip().lower()
        if key not in mapping:
            raise ValueError(f"{name} 字段必须使用 true/false、1/0 或 是/否")
        return mapping[key]

    return values.map(parse).astype(bool)


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


