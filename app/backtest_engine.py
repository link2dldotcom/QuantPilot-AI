"""Shared A-share execution assumptions for strategy backtests."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

LOT_SIZE = 100
DEFAULT_BUY_COMMISSION = 0.00025
DEFAULT_SELL_COMMISSION = 0.00025
STAMP_TAX = 0.0005
DEFAULT_SLIPPAGE = 0.001


def prepare_execution_bars(
    bars: pd.DataFrame,
    *,
    volume_column: str = "volume",
) -> pd.DataFrame:
    data = bars.copy().sort_values("trade_date").reset_index(drop=True)
    data["trade_date"] = pd.to_datetime(data["trade_date"], errors="coerce")
    previous_close = data["close"].shift(1)

    if "is_suspended" in data.columns:
        data["_is_suspended"] = data["is_suspended"].fillna(False).astype(bool)
    else:
        data["_is_suspended"] = (
            data[volume_column].fillna(0).le(0)
        )

    if "is_limit_up" in data.columns:
        data["_is_limit_up"] = data["is_limit_up"].fillna(False).astype(bool)
    else:
        data["_is_limit_up"] = (
            previous_close.gt(0)
            & data["close"].ge(previous_close * 1.095)
            & data["high"].eq(data["low"])
        )

    if "is_limit_down" in data.columns:
        data["_is_limit_down"] = data["is_limit_down"].fillna(False).astype(bool)
    else:
        data["_is_limit_down"] = (
            previous_close.gt(0)
            & data["close"].le(previous_close * 0.905)
            & data["high"].eq(data["low"])
        )
    return data


def affordable_quantity(
    cash: float,
    reference_price: float,
    *,
    budget_ratio: float = 1.0,
    buy_commission: float = DEFAULT_BUY_COMMISSION,
    slippage: float = DEFAULT_SLIPPAGE,
) -> int:
    if not math.isfinite(cash) or cash <= 0:
        return 0
    if not math.isfinite(reference_price) or reference_price <= 0:
        return 0
    if not math.isfinite(budget_ratio) or budget_ratio <= 0:
        return 0
    fill_price = reference_price * (1 + slippage)
    affordable_cash = cash * budget_ratio
    return int(
        affordable_cash
        / (fill_price * (1 + buy_commission))
        / LOT_SIZE
    ) * LOT_SIZE


def round_sell_quantity(quantity: int, lot_size: int = LOT_SIZE) -> int:
    quantity = max(0, int(quantity))
    return quantity // lot_size * lot_size


def buy_fill(
    cash: float,
    reference_price: float,
    *,
    budget_ratio: float = 1.0,
    buy_commission: float = DEFAULT_BUY_COMMISSION,
    slippage: float = DEFAULT_SLIPPAGE,
) -> tuple[int, float, float]:
    quantity = affordable_quantity(
        cash,
        reference_price,
        budget_ratio=budget_ratio,
        buy_commission=buy_commission,
        slippage=slippage,
    )
    if quantity == 0:
        return 0, 0.0, 0.0
    fill_price = reference_price * (1 + slippage)
    cost = quantity * fill_price * (1 + buy_commission)
    return quantity, fill_price, cost


def sell_fill(
    quantity: int,
    reference_price: float,
    *,
    sell_commission: float = DEFAULT_SELL_COMMISSION,
    stamp_tax: float = STAMP_TAX,
    slippage: float = DEFAULT_SLIPPAGE,
) -> tuple[float, float]:
    quantity = round_sell_quantity(quantity)
    if quantity == 0:
        return 0.0, 0.0
    fill_price = reference_price * (1 - slippage)
    gross = quantity * fill_price
    cost = gross * (sell_commission + stamp_tax)
    return fill_price, gross - cost


def can_execute(row: pd.Series, side: str) -> bool:
    suspended = bool(row.get("_is_suspended", False))
    if suspended:
        return False
    if side == "buy":
        return not bool(row.get("_is_limit_up", False))
    if side == "sell":
        return not bool(row.get("_is_limit_down", False))
    return False
