from types import SimpleNamespace

import pytest

from app import services


def test_strategy_pool_returns_latest_advice_and_isolates_insufficient_data(
    monkeypatch,
):
    stocks = [
        SimpleNamespace(
            symbol="600001",
            name="示例股份",
            group="holding",
            quantity=300,
        ),
        SimpleNamespace(
            symbol="600002",
            name="数据不足",
            group="watchlist",
            quantity=0,
        ),
    ]
    monkeypatch.setattr(services, "get_stocks", lambda db: stocks)

    def fake_backtest(db, symbol, **kwargs):
        if symbol == "600002":
            raise ValueError("Insufficient history: got 12 rows; need at least 50")
        return {
            "today_advice": {
                "signal_date": "2026-11-18",
                "action": "sell",
                "title": "策略止损信号",
                "detail": "触发止损。",
                "suggested_quantity": 300,
                "score": None,
            },
            "chart_data": [{"close": 10.5}],
        }

    monkeypatch.setattr(services, "backtest_symbol", fake_backtest)

    result = services.screen_strategy_pool(None, strategy="oversold_rebound")

    assert result["total_count"] == 2
    assert result["screened_count"] == 1
    assert result["unavailable_count"] == 1
    assert result["action_counts"]["sell"] == 1
    assert result["stocks"][0] == {
        "symbol": "600001",
        "name": "示例股份",
        "group": "holding",
        "position_quantity": 300,
        "status": "ok",
        "trade_date": "2026-11-18",
        "close": 10.5,
        "action": "sell",
        "title": "策略止损信号",
        "detail": "触发止损。",
        "suggested_quantity": 300,
        "score": None,
    }
    assert result["stocks"][1]["status"] == "insufficient_data"


def test_score_strategy_pool_validates_score_thresholds():
    with pytest.raises(ValueError, match="less than"):
        services.screen_strategy_pool(
            None,
            strategy="score_threshold",
            entry_score_threshold=50,
            exit_score_threshold=50,
        )


def test_scan_universe_supports_score_sort(monkeypatch):
    stocks = [
        SimpleNamespace(symbol="600001"),
        SimpleNamespace(symbol="600002"),
        SimpleNamespace(symbol="600003"),
    ]
    monkeypatch.setattr(services, "get_stocks", lambda db, symbol=None: stocks)

    scores = {
        "600001": 80,
        "600002": 40,
        "600003": None,
    }

    def fake_scan_symbol(db, stock):
        score = scores[stock.symbol]
        result = {"symbol": stock.symbol}
        if score is not None:
            result["total_score"] = score
        return result

    monkeypatch.setattr(services, "scan_symbol", fake_scan_symbol)

    assert [
        item["symbol"] for item in services.scan_universe(None, score_sort="desc")
    ] == ["600001", "600002", "600003"]
    assert [
        item["symbol"] for item in services.scan_universe(None, score_sort="asc")
    ] == ["600002", "600001", "600003"]

    with pytest.raises(ValueError, match="score_sort"):
        services.scan_universe(None, score_sort="invalid")
