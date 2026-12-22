import copy

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import llm_client, stock_agent
from app.db import Base
from app.indicators import add_indicators
from app.models import DailyBar, Stock
from app.stock_agent import (
    analyze_stock_with_llm,
    build_stock_context,
    format_context_markdown,
)

MTF_ADVICE = {
    "strategy": "ashare_mtf",
    "signal_date": "2026-12-14",
    "close": 15.8,
    "action": "wait",
    "title": "等待多周期条件",
    "detail": "入场条件尚未全部满足；该结果仅为规则筛查。",
    "checks": [
        {"name": "日线多头排列", "passed": True, "description": "收盘高于EMA20/EMA60"},
        {"name": "60M回调缩量", "passed": False, "description": "最近3根均量低于峰值50%"},
        {"name": "板块热度", "passed": None, "description": "未接入板块排名"},
    ],
    "position_quantity": 1000,
    "suggested_quantity": 0,
    "execution": "信号为研究参考；A股T+1下买入后次日方可卖出",
    "timeframes": {"daily_bars": 420, "hourly_bars": 120},
    "data_warning": "板块热度、资金流及公告/ST风险未接入；请人工核验。",
}


@pytest.fixture(autouse=True)
def stub_mtf_advice(monkeypatch):
    """避免单元测试访问分钟行情网络接口。"""
    monkeypatch.setattr(
        stock_agent,
        "_load_mtf_advice",
        lambda db, symbol: copy.deepcopy(MTF_ADVICE),
    )


def _make_bars(count: int = 420, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=count)
    trend = np.linspace(10.0, 16.0, count)
    wave = np.sin(np.linspace(0, 6 * np.pi, count)) * 0.8
    close = trend + wave + rng.normal(0, 0.05, count)
    open_price = close + rng.normal(0, 0.1, count)
    high = np.maximum(open_price, close) + np.abs(rng.normal(0, 0.12, count))
    low = np.minimum(open_price, close) - np.abs(rng.normal(0, 0.12, count))
    volume = rng.integers(50_000, 200_000, count).astype(float)
    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": volume * close * 100,
            "turnover_rate": rng.uniform(0.5, 3.0, count),
            "pct_change": pd.Series(close).pct_change().fillna(0) * 100,
        }
    )


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    session.add(
        Stock(
            symbol="600000",
            name="浦发银行",
            group="watchlist",
            quantity=1000,
            cost_price=12.5,
        )
    )
    frame = _make_bars()
    for item in frame.to_dict("records"):
        session.add(
            DailyBar(
                symbol="600000",
                trade_date=item["trade_date"].date(),
                open=float(item["open"]),
                high=float(item["high"]),
                low=float(item["low"]),
                close=float(item["close"]),
                volume=float(item["volume"]),
                amount=float(item["amount"]),
                turnover_rate=float(item["turnover_rate"]),
                pct_change=float(item["pct_change"]),
            )
        )
    session.commit()
    yield session
    session.close()


def test_build_stock_context_includes_strategy_results(db_session):
    context = build_stock_context(db_session, "600000")

    assert context["name"] == "浦发银行"
    assert context["group"] == "watchlist"
    assert context["bar_count"] == 420
    assert context["latest"]["close"] is not None
    assert context["latest"]["volume_ratio_5d"] is not None
    assert context["latest"]["turnover_rate"] is not None
    assert context["score"] is not None
    assert context["long_term"] is not None
    assert context["candlestick"] is not None
    assert context["volume_turnover"] is not None
    assert context["volume_turnover"]["stage_name"]
    assert context["bias"] is not None
    assert set(context["bias"]["signals"]) == {
        "BIAS_OVERSOLD",
        "BIAS_PULLBACK",
        "BIAS_DIVERGENCE",
    }
    assert set(context["strategy_advice"]) == {
        "oversold_rebound",
        "boll_kdj_rsi",
        "ashare_mtf",
    }
    for advice in context["strategy_advice"].values():
        assert advice["signal_date"]
        assert advice["action"] in {"buy", "sell", "reduce", "wait", "hold"}
        assert advice["checks"]
    assert context["warnings"] == []
    assert len(context["recent_bars"]) == 10


def test_format_context_markdown_declares_units(db_session):
    context = build_stock_context(db_session, "600000")
    markdown = format_context_markdown(context)

    assert "价格与成本：元" in markdown
    assert "成交量：手（1手=100股）" in markdown
    assert "日线量比近似值（当日成交量/此前5日均量）" in markdown
    assert "不是盘中同一时点的分钟量比" in markdown
    assert "量比与换手率口诀分析" in markdown
    assert "不能证明资金净流入" in markdown
    assert "## 六因子评分" in markdown
    assert "## 中长期趋势" in markdown
    assert "## K线形态与口诀" in markdown
    assert "## 量价共振超跌反弹策略" in markdown
    assert "## 布林KDJ RSI共振策略" in markdown
    assert "## 多周期共振交易策略" in markdown
    assert "## BIAS乖离率策略" in markdown
    assert "BIAS6" in markdown
    assert "BIAS12" in markdown
    assert "BIAS24" in markdown
    assert "BIAS_PULLBACK" in markdown
    assert "风险收益比" in markdown
    assert "条件触发后的规则动作分类" in markdown
    assert "出场条件 BIAS6达到短线过热区" in markdown
    assert "有效跌破MA20" in markdown
    assert "## 量比 + 换手率 + 均线（九阶段口诀）" in markdown
    assert "阶段判定" in markdown
    assert "均线：" in markdown
    assert "60分钟" in markdown
    assert "条件检查" in markdown
    assert "600000" in markdown


def test_analyze_stock_with_llm_sends_context(monkeypatch, db_session):
    captured: dict = {}

    def fake_chat(messages, *, provider=None, temperature=0.3):
        captured["messages"] = messages
        captured["provider"] = provider
        return {
            "provider": "glm",
            "provider_label": "智谱 GLM-4-Flash",
            "model": "glm-4-flash",
            "content": "结论摘要：测试回复",
        }

    monkeypatch.setattr(stock_agent, "chat", fake_chat)

    result = analyze_stock_with_llm(
        db_session,
        "600000",
        question="当前是否适合加仓？",
        provider="glm",
    )

    assert result["provider"] == "glm"
    assert result["name"] == "浦发银行"
    assert result["symbol"] == "600000"
    assert "个股数据快照" in result["context_markdown"]
    assert captured["provider"] == "glm"
    assert captured["messages"][0]["role"] == "system"
    assert "不得编造" in captured["messages"][0]["content"]
    assert "当前是否适合加仓？" in captured["messages"][1]["content"]
    assert "成交量：手" in captured["messages"][1]["content"]
    assert "量价共振超跌反弹策略" in captured["messages"][1]["content"]
    assert "布林KDJ RSI共振策略" in captured["messages"][1]["content"]
    assert "多周期共振交易策略" in captured["messages"][1]["content"]
    assert "BIAS乖离率策略条件检查" in captured["messages"][1]["content"]
    assert "BIAS_OVERSOLD" in captured["messages"][1]["content"]
    assert "BIAS_PULLBACK" in captured["messages"][1]["content"]
    assert "BIAS_DIVERGENCE" in captured["messages"][1]["content"]
    assert "不得仅凭BIAS或总分给出最终买入结论" in captured["messages"][0]["content"]
    assert "动作分类" in captured["messages"][1]["content"]
    assert "比较日线量比与此前5个交易日均量" in captured["messages"][0]["content"]
    assert "换手率不等同于资金净流入" in captured["messages"][0]["content"]
    assert "【量价共振超跌反弹策略条件检查】" in captured["messages"][1]["content"]
    assert "【布林KDJ RSI共振策略条件检查】" in captured["messages"][1]["content"]
    assert "【多周期共振交易策略条件检查】" in captured["messages"][1]["content"]
    assert "：【通过】" in captured["messages"][1]["content"] or "：【未通过】" in captured["messages"][1]["content"]


def test_mtf_failure_records_warning(monkeypatch, db_session):
    def boom(db, symbol):
        raise RuntimeError("60分钟行情不可用")

    monkeypatch.setattr(stock_agent, "_load_mtf_advice", boom)

    context = build_stock_context(db_session, "600000")

    assert "ashare_mtf" not in context["strategy_advice"]
    assert any("多周期共振交易策略不可用" in warning for warning in context["warnings"])
    assert "多周期共振交易策略不可用" in format_context_markdown(context)


def test_bias_insufficient_history_records_warning(monkeypatch, db_session):
    def insufficient_history(bars, *, symbol=None, bias_period=6):
        raise ValueError("BIAS策略至少需要 30 根日线，当前只有 20 根")

    monkeypatch.setattr(stock_agent, "analyze_bias", insufficient_history)

    context = build_stock_context(db_session, "600000")

    assert context["bias"] is None
    assert any("BIAS乖离率策略不可用" in warning for warning in context["warnings"])
    assert "BIAS乖离率分析不可用" in format_context_markdown(context)


def test_chat_always_uses_glm(monkeypatch):
    monkeypatch.setattr(
        llm_client,
        "_chat_glm",
        lambda messages, temperature: {
            "provider": "glm",
            "provider_label": "智谱 GLM-4-Flash",
            "model": "glm-4-flash",
            "content": "GLM 回复",
        },
    )

    for provider in ("auto", "glm", "ollama"):
        result = llm_client.chat(
            [{"role": "user", "content": "hi"}], provider=provider
        )
        assert result["provider"] == "glm"
        assert result["content"] == "GLM 回复"


def test_daily_volume_ratio_compares_today_with_previous_five_sessions():
    dates = pd.bdate_range("2024-01-02", periods=26)
    volumes = [10, 20, 30, 40, 50] * 5 + [45]
    bars = pd.DataFrame({
        "trade_date": dates,
        "open": [10.0] * 26,
        "high": [10.2] * 26,
        "low": [9.8] * 26,
        "close": [10.0] * 26,
        "volume": volumes,
    })

    enriched = add_indicators(bars)

    assert pd.isna(enriched.loc[:4, "volume_ratio_5d"]).all()
    assert enriched.loc[25, "volume_ratio_5d"] == pytest.approx(1.5)


def test_chat_wraps_glm_failure(monkeypatch):
    monkeypatch.setattr(
        llm_client,
        "_chat_glm",
        lambda messages, temperature: (_ for _ in ()).throw(
            RuntimeError("invalid_api_key")
        ),
    )

    with pytest.raises(llm_client.LLMUnavailableError) as excinfo:
        llm_client.chat([{"role": "user", "content": "hi"}], provider="glm")

    assert "智谱 GLM" in str(excinfo.value)
