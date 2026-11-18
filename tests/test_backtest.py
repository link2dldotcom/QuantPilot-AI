import pandas as pd
import pytest

import app.backtest as backtest_module
from app.backtest import backtest_bars


def test_backtest_executes_next_open_and_reports_trade_metrics(monkeypatch):
    rows = 65
    opens = [100.0] * rows
    opens[61] = 110
    opens[64] = 90
    scores = [0.0] * rows
    scores[59] = 70
    scores[60] = 40
    scores[62] = 70
    scores[63] = 40
    frame = pd.DataFrame(
        {
            "trade_date": pd.date_range("2025-01-01", periods=rows).date,
            "open": opens,
            "high": [120.0] * rows,
            "low": [80.0] * rows,
            "close": [100.0] * rows,
            "volume": [1000.0] * rows,
            "mock_score": scores,
        }
    )

    def fake_score_latest(history):
        return {"total_score": history.iloc[-1]["mock_score"]}

    monkeypatch.setattr(backtest_module, "score_latest", fake_score_latest)
    result = backtest_bars(frame, initial_capital=10_000, cost_rate=0.001)

    assert result["trade_count"] == 2
    assert result["trades"][0]["entry_date"] == str(frame.iloc[60]["trade_date"])
    assert result["trades"][0]["exit_date"] == str(frame.iloc[61]["trade_date"])
    assert result["trades"][0]["exit_price"] == 110
    assert result["trades"][1]["exit_price"] == 90
    assert result["win_rate_pct"] == 50
    assert result["profit_loss_ratio"] > 0
    assert result["max_drawdown_pct"] < 0
    assert result["cost_per_side_pct"] == 0.1
    expected_ending_equity = (
        10_000 / (100 * 1.001) * 110 * 0.999
        / (100 * 1.001) * 90 * 0.999
    )
    assert result["ending_equity"] == pytest.approx(expected_ending_equity, abs=0.01)
    assert result["total_return_pct"] == pytest.approx(
        (expected_ending_equity / 10_000 - 1) * 100, abs=0.0001
    )
    assert result["annualized_return_pct"] == pytest.approx(
        ((expected_ending_equity / 10_000) ** (252 / (rows - 1)) - 1) * 100,
        abs=0.0001,
    )
