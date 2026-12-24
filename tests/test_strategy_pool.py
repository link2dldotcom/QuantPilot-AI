from types import SimpleNamespace

import pandas as pd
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


def test_score_strategy_pool_keeps_overheated_advice_from_backtest(monkeypatch):
    stocks = [
        SimpleNamespace(symbol="600001", name="过热股", group="watchlist", quantity=0),
    ]
    monkeypatch.setattr(services, "get_stocks", lambda db: stocks)

    def fake_backtest(db, symbol, **kwargs):
        return {
            "today_advice": {
                "signal_date": "2026-12-21",
                "action": "wait",
                "title": "过热过滤·观察不买入",
                "detail": "最新总分 80.0/100，达到买入阈值 65；过热过滤：乖离 46.2%，短线透支。",
                "suggested_quantity": 0,
                "score": 80,
            },
            "chart_data": [{"close": 10.5}],
        }

    monkeypatch.setattr(services, "backtest_symbol", fake_backtest)

    result = services.screen_strategy_pool(None, strategy="score_threshold")
    row = result["stocks"][0]

    assert row["action"] == "wait"
    assert row["title"] == "过热过滤·观察不买入"
    assert row["suggested_quantity"] == 0
    assert "过热过滤" in row["detail"]


def test_score_strategy_pool_validates_score_thresholds():
    with pytest.raises(ValueError, match="less than"):
        services.screen_strategy_pool(
            None,
            strategy="score_threshold",
            entry_score_threshold=50,
            exit_score_threshold=50,
        )


def test_long_term_strategy_pool_maps_signal_to_advice(monkeypatch):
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
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: SimpleNamespace(empty=False))

    def fake_analyze(bars, symbol=None, **kwargs):
        if symbol == "600002":
            raise ValueError("中长期策略至少需要 260 根日线，当前只有 100 根")
        return {
            "as_of_date": "2026-11-20",
            "indicators": {"close": 12.34},
            "signal": {
                "action": "buy_watch",
                "title": "买入观察",
                "detail": "评分 78，2 个周期趋势向上。",
                "total_score": 78.0,
            },
            "position": {"suggested_quantity": 500},
        }

    monkeypatch.setattr(services, "analyze_long_term", fake_analyze)

    result = services.screen_strategy_pool(None, strategy="long_term_trend")

    assert result["screened_count"] == 1
    assert result["unavailable_count"] == 1
    assert result["action_counts"]["buy"] == 1
    assert result["stocks"][0]["action"] == "buy"
    assert result["stocks"][0]["title"] == "买入观察"
    assert result["stocks"][0]["suggested_quantity"] == 500
    assert result["stocks"][0]["score"] == 78.0


def test_right_side_strategy_pool_maps_plan_to_advice(monkeypatch):
    stocks = [
        SimpleNamespace(symbol="600001", name="示例股份", group="watchlist", quantity=0),
        SimpleNamespace(symbol="600003", name="加仓示例", group="holding", quantity=600),
        SimpleNamespace(symbol="600002", name="数据不足", group="watchlist", quantity=0),
    ]
    monkeypatch.setattr(services, "get_stocks", lambda db: stocks)
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: SimpleNamespace(empty=False))

    def fake_analyze(bars, symbol=None, **kwargs):
        if symbol == "600002":
            raise ValueError("右侧交易策略至少需要 80 根日线，当前只有 40 根")
        stage = "add_ready" if symbol == "600003" else "first_entry_ready"
        return {
            "as_of_date": "2026-12-14",
            "indicators": {"close": 21.05},
            "state": {
                "stage": stage,
                "stage_label": "可补仓 40%" if stage == "add_ready" else "回踩+止跌K线，可建首笔 60%",
            },
            "signal": {"title": "首笔 60% 建仓", "detail": "回踩到位并收出止跌K线。"},
            "plan": {"first_quantity": 900, "add_quantity": 500},
        }

    monkeypatch.setattr(services, "analyze_right_side", fake_analyze)

    result = services.screen_strategy_pool(None, strategy="right_side_pullback")

    assert result["strategy"] == "right_side_pullback"
    assert result["screened_count"] == 2
    assert result["action_counts"]["buy"] == 2
    first, add, unavailable = result["stocks"]
    assert first["suggested_quantity"] == 900
    assert "900 股（60%）" in first["detail"]
    assert first["title"] == "回踩+止跌K线，可建首笔 60%"
    assert add["title"] == "可补仓 40%"
    assert add["suggested_quantity"] == 500
    assert unavailable["status"] == "insufficient_data"


def test_left_side_strategy_pool_maps_plan_to_advice(monkeypatch):
    stocks = [
        SimpleNamespace(symbol="600011", name="左侧首笔", group="watchlist", quantity=0),
        SimpleNamespace(symbol="600013", name="左侧加仓", group="holding", quantity=600),
        SimpleNamespace(symbol="600014", name="左侧止盈", group="holding", quantity=300),
        SimpleNamespace(symbol="600012", name="数据不足", group="watchlist", quantity=0),
    ]
    monkeypatch.setattr(services, "get_stocks", lambda db: stocks)
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: SimpleNamespace(empty=False))

    def fake_analyze(bars, symbol=None, **kwargs):
        if symbol == "600012":
            raise ValueError("左侧交易策略至少需要 80 根日线，当前只有 40 根")
        if symbol == "600013":
            stage, label = "add2_ready", "二次急跌到位，可加仓 40%"
        elif symbol == "600014":
            stage, label = "exit_ready", "触发卖出条件，次日开盘执行"
        else:
            stage, label = "first_entry_ready", "超跌共振成立，可建首笔 30%"
        return {
            "as_of_date": "2026-12-15",
            "indicators": {"close": 7.42},
            "state": {"stage": stage, "stage_label": label},
            "signal": {"title": "首笔 30% 建仓", "detail": "超跌共振成立。"},
            "plan": {"tranche_quantities": [900, 1200, 900]},
        }

    monkeypatch.setattr(services, "analyze_left_side", fake_analyze)

    result = services.screen_strategy_pool(None, strategy="left_side_reversion")

    assert result["strategy"] == "left_side_reversion"
    assert result["screened_count"] == 3
    assert result["action_counts"]["buy"] == 2
    assert result["action_counts"]["sell"] == 1
    first, add, take_profit, unavailable = result["stocks"]
    assert first["suggested_quantity"] == 900
    assert "900 股（30%）" in first["detail"]
    assert "1200 股（40%）" in first["detail"]
    assert first["title"] == "超跌共振成立，可建首笔 30%"
    assert add["suggested_quantity"] == 1200
    assert add["title"] == "二次急跌到位，可加仓 40%"
    assert take_profit["action"] == "sell"
    assert take_profit["suggested_quantity"] == 0
    assert unavailable["status"] == "insufficient_data"


def test_bias_strategy_pool_keeps_signals_separate_and_requires_manual_risk_review(
    monkeypatch,
):
    stocks = [
        SimpleNamespace(
            symbol="600031", name="确认股", group="holding", quantity=200,
        ),
        SimpleNamespace(
            symbol="600032", name="观察股", group="watchlist", quantity=0,
        ),
        SimpleNamespace(
            symbol="600033", name="数据不足", group="watchlist", quantity=0,
        ),
    ]
    monkeypatch.setattr(services, "get_stocks", lambda db: stocks)
    monkeypatch.setattr(
        services, "load_bars", lambda db, symbol: SimpleNamespace(empty=False)
    )

    def fake_analyze(bars, symbol=None):
        if symbol == "600033":
            raise ValueError("BIAS策略至少需要 30 根日线，当前只有 20 根")
        status = "confirmed" if symbol == "600031" else "watch"
        signals = {
            "BIAS_OVERSOLD": {"status": status, "reason": "超跌状态"},
            "BIAS_PULLBACK": {"status": "inactive", "reason": "无趋势回踩"},
            "BIAS_DIVERGENCE": {"status": "inactive", "reason": "无底背离"},
        }
        return {
            "as_of_date": "2026-12-21",
            "indicators": {"close": 10.5},
            "signals": signals,
            "score": {
                "total_score": 72.5,
                "available_weight_pct": 85,
                "hard_risk_filters": [
                    {"name": "MA20过滤", "passed": True},
                    {"name": "风险收益比", "passed": None},
                ],
            },
        }

    monkeypatch.setattr(services, "analyze_bias", fake_analyze)

    result = services.screen_strategy_pool(None, strategy="bias")

    assert result["strategy"] == "bias"
    assert result["screened_count"] == 2
    assert result["unavailable_count"] == 1
    assert result["action_counts"]["hold"] == 1
    assert result["action_counts"]["wait"] == 1
    confirmed, watching, unavailable = result["stocks"]
    assert confirmed["title"] == "BIAS确认信号·待人工风控核验"
    assert confirmed["action"] == "hold"
    assert confirmed["suggested_quantity"] == 0
    assert confirmed["score"] == 72.5
    assert "风险收益比须人工确认" in confirmed["detail"]
    assert watching["title"] == "BIAS观察中"
    assert watching["action"] == "wait"
    assert "BIAS_PULLBACK" not in watching["detail"]
    assert unavailable["status"] == "insufficient_data"


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError, match="Unknown strategy"):
        services.screen_strategy_pool(None, strategy="not_a_strategy")


def _surge_frame(final_volume: float = 160000.0):
    """79 根横盘 + 5 根回落 + 末根放量收复 MA55，仍处 60 日低点附近。"""
    rows = []
    dates = pd.bdate_range("2025-01-02", periods=85)
    for index, trade_date in enumerate(dates):
        close = 10.0 if index < 79 else 9.5
        volume = 100000.0
        turnover = 2.0
        if index == len(dates) - 1:
            close = 10.05
            volume = final_volume
            turnover = 3.0
        rows.append(
            {
                "trade_date": trade_date.date(),
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": volume,
                "amount": close * volume * 100,
                "turnover_rate": turnover,
                "pct_change": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_low_position_surge_advice_flags_first_volume_breakout(monkeypatch):
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: _surge_frame())
    stock = SimpleNamespace(symbol="600021", quantity=0)

    advice = services._low_position_surge_pool_advice(None, stock)

    assert advice["action"] == "buy"
    assert advice["title"] == "低位放量启动"
    assert advice["suggested_quantity"] > 0
    assert "首次收盘站上 MA55" in advice["detail"]


def test_low_position_surge_advice_waits_without_volume_expansion(monkeypatch):
    monkeypatch.setattr(
        services, "load_bars", lambda db, symbol: _surge_frame(final_volume=105000.0)
    )
    stock = SimpleNamespace(symbol="600022", quantity=0)

    advice = services._low_position_surge_pool_advice(None, stock)

    assert advice["action"] == "wait"
    assert advice["title"] == "未触发低位放量启动"
    assert "成交量 ≥1.3 倍 20 日均量" in advice["detail"]


def test_candlestick_strategy_pool_maps_signal_to_advice(monkeypatch):
    stocks = [SimpleNamespace(symbol="600003", name="口诀股份", group="holding", quantity=0)]
    monkeypatch.setattr(services, "get_stocks", lambda db: stocks)
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: SimpleNamespace(empty=False))
    monkeypatch.setattr(
        services,
        "analyze_candlestick",
        lambda bars, symbol=None: {
            "as_of_date": "2026-11-20",
            "indicators": {"close": 8.88},
            "signal": {
                "action": "buy_watch",
                "title": "买入观察",
                "detail": "看涨吞没与均线共振。",
                "total_score": 76.5,
            },
            "position": {"suggested_quantity": 300},
        },
    )

    result = services.screen_strategy_pool(None, strategy="candlestick_pattern")

    assert result["screened_count"] == 1
    assert result["action_counts"]["buy"] == 1
    row = result["stocks"][0]
    assert row["action"] == "buy"
    assert row["trade_date"] == "2026-11-20"
    assert row["close"] == 8.88
    assert row["suggested_quantity"] == 300
    assert row["score"] == 76.5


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
    coverages = {
        "600001": ("full", 100),
        "600002": ("medium", 70),
        "600003": ("low", 40),
    }

    def fake_scan_symbol(db, stock):
        score = scores[stock.symbol]
        result = {"symbol": stock.symbol}
        if score is not None:
            result["total_score"] = score
            result["coverage_group"] = coverages[stock.symbol][0]
            result["available_factors_weight_pct"] = coverages[stock.symbol][1]
        return result

    monkeypatch.setattr(services, "scan_symbol", fake_scan_symbol)

    assert [
        item["symbol"] for item in services.scan_universe(None, score_sort="desc")
    ] == ["600001", "600002", "600003"]
    assert [
        item["symbol"] for item in services.scan_universe(None, score_sort="asc")
    ] == ["600001", "600002", "600003"]

    with pytest.raises(ValueError, match="score_sort"):
        services.scan_universe(None, score_sort="invalid")
