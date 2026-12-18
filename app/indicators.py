import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Input must be sorted ascending by trade_date and contain OHLCV columns."""
    out = df.copy().sort_values("trade_date").reset_index(drop=True)
    for window in (5, 10, 20, 55):
        out[f"ma{window}"] = out["close"].rolling(window).mean()

    for window in (14, 20):
        typical_price = (out["high"] + out["low"] + out["close"]) / 3
        typical_sma = typical_price.rolling(window, min_periods=window).mean()
        mean_deviation = typical_price.rolling(
            window, min_periods=window
        ).apply(
            lambda values: np.mean(np.abs(values - np.mean(values))),
            raw=True,
        )
        out[f"cci{window}"] = (
            (typical_price - typical_sma)
            / (0.015 * mean_deviation.replace(0, np.nan))
        )
    out["cci"] = out["cci20"]

    out["volume_ma5"] = out["volume"].rolling(5).mean()
    out["volume_ma20"] = out["volume"].rolling(20).mean()
    out["volume_ratio_5_20"] = out["volume_ma5"] / out["volume_ma20"].replace(0, np.nan)
    previous_volume_ma5 = out["volume"].shift(1).rolling(5, min_periods=5).mean()
    out["volume_ratio_5d"] = (
        out["volume"] / previous_volume_ma5.replace(0, np.nan)
    )
    out["high_20d_prev"] = out["high"].shift(1).rolling(20).max()
    out["price_range_20d_pct"] = (
        out["high"].rolling(20).max() / out["low"].rolling(20).min() - 1
    ) * 100

    out["return_5d"] = out["close"].pct_change(5) * 100
    out["return_20d"] = out["close"].pct_change(20) * 100

    prev_close = out["close"].shift(1)
    true_range = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = true_range.rolling(14).mean()
    out["atr_pct"] = out["atr14"] / out["close"] * 100

    out["drawdown20"] = (
        out["close"] / out["close"].rolling(20).max() - 1
    ) * 100

    if "turnover_rate" in out.columns:
        out["turnover_ma20"] = out["turnover_rate"].rolling(20).mean()
        out["turnover_relative"] = (
            out["turnover_rate"] / out["turnover_ma20"].replace(0, np.nan)
        )
    else:
        out["turnover_ma20"] = np.nan
        out["turnover_relative"] = np.nan

    out["ma20_slope5"] = out["ma20"].pct_change(5) * 100

    if "chip_concentration_70" in out.columns:
        chip = pd.to_numeric(out["chip_concentration_70"], errors="coerce")
        out["chip_concentration_change_5d"] = chip.diff(5)
    else:
        out["chip_concentration_change_5d"] = np.nan

    if "main_net_inflow" in out.columns and "amount" in out.columns:
        main_net_inflow = pd.to_numeric(out["main_net_inflow"], errors="coerce")
        turnover_amount = pd.to_numeric(out["amount"], errors="coerce")
        out["main_net_inflow_5d"] = main_net_inflow.rolling(5, min_periods=5).sum()
        turnover_5d = turnover_amount.rolling(5, min_periods=5).sum()
        out["main_net_inflow_ratio_5d"] = (
            out["main_net_inflow_5d"] / turnover_5d.replace(0, np.nan)
        )
    else:
        out["main_net_inflow_5d"] = np.nan
        out["main_net_inflow_ratio_5d"] = np.nan
    return out
