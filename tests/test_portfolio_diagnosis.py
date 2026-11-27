import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents import portfolio_diagnosis
from app.agents.portfolio_diagnosis import diagnose_portfolio
from app.db import Base
from app.models import DailyBar, Stock


def _make_bars(count: int = 420, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=count)
    trend = np.linspace(12.0, 18.0, count)
    wave = np.sin(np.linspace(0, 6 * np.pi, count)) * 0.9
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
    session.add_all(
        [
            Stock(
                symbol="600000",
                name="浦发银行",
                group="portfolio",
                quantity=1000,
                cost_price=12.5,
            ),
            # 无本地行情，应在结果中标记为不可用
            Stock(
                symbol="600001",
                name="邯郸钢铁",
                group="portfolio",
                quantity=200,
                cost_price=10.0,
            ),
            # 无持仓，应被排除
            Stock(
                symbol="600002",
                name="齐鲁石化",
                group="watchlist",
                quantity=0,
                cost_price=None,
            ),
            # 已停用，应被排除
            Stock(
                symbol="600003",
                name="东北高速",
                group="portfolio",
                quantity=100,
                cost_price=5.0,
                enabled=False,
            ),
        ]
    )
    for item in _make_bars().to_dict("records"):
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


def test_diagnose_portfolio_uses_existing_signals(monkeypatch, db_session):
    captured: dict = {}

    def fake_chat(messages, *, provider=None, temperature=0.3):
        captured["messages"] = messages
        captured["provider"] = provider
        return {
            "provider": "glm",
            "provider_label": "智谱 GLM-4-Flash",
            "model": "glm-4-flash",
            "content": "组合解读：注意 600000 的止损位。",
        }

    monkeypatch.setattr(portfolio_diagnosis, "chat", fake_chat)

    result = diagnose_portfolio(db_session, question="组合风险如何？")

    assert result["holding_count"] == 2
    assert result["available_count"] == 1
    assert result["unavailable_symbols"] == ["600001"]
    assert result["as_of_date"]

    available = next(item for item in result["holdings"] if item["symbol"] == "600000")
    assert available["data_available"] is True
    assert available["market_value"] == round(available["close"] * 1000, 2)
    assert available["pnl"] == round((available["close"] - 12.5) * 1000, 2)
    assert {item["strategy"] for item in available["strategy_advice"]} == {
        "oversold_rebound",
        "boll_kdj_rsi",
    }
    assert isinstance(available["risk_flags"], list)

    unavailable = next(item for item in result["holdings"] if item["symbol"] == "600001")
    assert unavailable["data_available"] is False
    assert "诊断不可用" in unavailable["message"]

    assert result["ai_summary"] == "组合解读：注意 600000 的止损位。"
    assert result["ai_provider"] == "glm"
    assert result["ai_model"] == "glm-4-flash"
    assert result["ai_error"] is None

    prompt = captured["messages"][1]["content"]
    assert "持仓组合数据快照" in prompt
    assert "600000" in prompt
    assert "600001" in prompt
    assert "量价共振超跌反弹" in prompt
    assert "布林KDJ RSI共振" in prompt
    assert "组合风险如何？" in prompt


def test_diagnose_portfolio_can_skip_llm(monkeypatch, db_session):
    def fail_chat(*args, **kwargs):
        raise AssertionError("include_llm=False 时不应调用大模型")

    monkeypatch.setattr(portfolio_diagnosis, "chat", fail_chat)

    result = diagnose_portfolio(db_session, include_llm=False)

    assert result["ai_summary"] is None
    assert result["ai_error"] is None
    assert result["holding_count"] == 2


def test_diagnose_portfolio_requires_holdings():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        with pytest.raises(ValueError, match="没有持仓股"):
            diagnose_portfolio(session)
    finally:
        session.close()
