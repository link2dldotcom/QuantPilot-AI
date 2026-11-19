from datetime import date
from types import SimpleNamespace

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import data_provider, services
from app.db import Base
from app.models import DailyBar, Stock


def test_fetch_active_sectors_combines_board_types_and_sorts_by_turnover(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_industry_name_em",
        lambda: pd.DataFrame(
            {
                "板块名称": ["行业A", "行业B"],
                "板块代码": ["BK001", "BK002"],
                "涨跌幅": [1.2, 2.4],
                "换手率": [3.0, 1.0],
            }
        ),
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_concept_name_em",
        lambda: pd.DataFrame(
            {
                "板块名称": ["概念A"],
                "板块代码": ["BK003"],
                "涨跌幅": [4.1],
                "换手率": [5.0],
            }
        ),
    )

    result = data_provider.fetch_active_sectors(limit=2)

    assert [(item["type"], item["name"]) for item in result] == [
        ("concept", "概念A"),
        ("industry", "行业A"),
    ]


def test_fetch_sector_constituents_normalizes_and_deduplicates_codes(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_industry_cons_em",
        lambda symbol: pd.DataFrame(
            {
                "代码": ["300043", 43.0, "invalid"],
                "名称": ["星辉娱乐", "示例股", "无效代码"],
            }
        ),
    )

    result = data_provider.fetch_sector_constituents("industry", "BK001")

    assert result == [
        {"symbol": "300043", "name": "星辉娱乐"},
        {"symbol": "000043", "name": "示例股"},
    ]


def test_fetch_stock_name_reads_company_short_name(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_individual_info_em",
        lambda symbol: pd.DataFrame(
            {"item": ["股票代码", "股票简称"], "value": [symbol, "示例公司"]}
        ),
    )

    assert data_provider.fetch_stock_name("300001") == "示例公司"


def test_fetch_main_board_chinext_stocks_filters_online_universe(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_zh_a_spot_em",
        lambda: pd.DataFrame(
            {
                "代码": [
                    "000001", "000002", "000003", "000004", "003001",
                    "600001", "300001", "301001", "688001", "830001",
                ],
                "名称": [
                    "主板一", "ST示例", "*ST示例", "退市示例", "主板二",
                    "主板三", "创业一", "创业二", "科创板", "北交所",
                ],
            }
        ),
    )

    result = data_provider.fetch_main_board_chinext_stocks()

    assert [(item["symbol"], item["board"]) for item in result] == [
        ("000001", "主板"),
        ("003001", "主板"),
        ("300001", "创业板"),
        ("301001", "创业板"),
        ("600001", "主板"),
    ]


def test_sync_symbol_saves_missing_stock_name(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(services, "fetch_stock_name", lambda symbol: "示例公司")
    monkeypatch.setattr(
        services,
        "fetch_daily_bars",
        lambda symbol, end_date=None: pd.DataFrame(
            {
                "trade_date": [date(2025, 1, 2)],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "volume": [1000.0],
                "amount": [10500.0],
                "turnover_rate": [1.0],
                "pct_change": [5.0],
            }
        ),
    )
    monkeypatch.setattr(
        services,
        "fetch_supplemental_factors",
        lambda symbol: (pd.DataFrame(columns=["trade_date"]), []),
    )

    with Session(engine) as db:
        db.add(Stock(symbol="300001", name=None))
        db.commit()

        result = services.sync_symbol(db, "300001")

        assert result["name"] == "示例公司"
        assert result["status"] == "ok"
        assert db.get(Stock, "300001").name == "示例公司"


def test_main_board_chinext_ranking_returns_top_ten_strictly_over_80(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    symbols = [f"000{number:03d}" for number in range(1, 12)]
    symbols.append("300001")
    candidates = [
        {
            "symbol": symbol,
            "name": symbol,
            "board": "创业板" if symbol.startswith("3") else "主板",
        }
        for symbol in symbols
    ]
    monkeypatch.setattr(services, "fetch_main_board_chinext_stocks", lambda: candidates)

    def fake_score_online_symbol(symbol, name):
        if symbol == "000011":
            return {"symbol": symbol, "name": name, "status": "insufficient_data"}
        score = 95 if symbol == "300001" else 80 + int(symbol[-3:])
        return {
            "symbol": symbol,
            "name": name,
            "status": "ok",
            "total_score": score,
            "signal": "watch",
            "trade_date": "2025-01-02",
            "close": 10.0,
            "available_factors_weight_pct": 100,
            "patterns": [],
        }

    monkeypatch.setattr(services, "score_online_symbol", fake_score_online_symbol)

    with Session(engine) as db:
        db.add(
            Stock(
                symbol="300001",
                name="原有名称",
                group="holding",
                quantity=100,
                cost_price=10,
            )
        )
        db.commit()
        result = services.main_board_chinext_top_stocks(db)

    assert result["candidate_count"] == 12
    assert result["scored_count"] == 11
    assert result["qualified_count"] == 11
    assert len(result["stocks"]) == 10
    assert result["stocks"][0]["symbol"] == "300001"
    assert all(stock["total_score"] > 80 for stock in result["stocks"])
    assert "688001" not in [stock["symbol"] for stock in result["stocks"]]
    assert result["managed_stock_count"] == 10
    with Session(engine) as db:
        managed_stocks = db.query(Stock).filter(Stock.enabled.is_(True)).all()
        assert len(managed_stocks) == 10
        assert db.get(Stock, "000002").group == "watchlist"
        assert db.get(Stock, "000001") is None
        holding = db.get(Stock, "300001")
        assert holding.group == "holding"
        assert holding.quantity == 100


def test_active_sector_ranking_scores_only_locally_cached_members(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    sectors = [
        {
            "type": "industry",
            "name": "行业A",
            "code": "BK001",
            "pct_change": 1.0,
            "turnover_rate": 5.0,
        },
        {
            "type": "concept",
            "name": "概念A",
            "code": "BK002",
            "pct_change": 2.0,
            "turnover_rate": 4.0,
        },
    ]
    constituents = {
        "BK001": [
            {"symbol": "300001", "name": "股票1"},
            {"symbol": "300003", "name": "股票3"},
        ],
        "BK002": [
            {"symbol": "300001", "name": "股票1"},
            {"symbol": "300002", "name": "股票2"},
        ],
    }
    monkeypatch.setattr(services, "fetch_active_sectors", lambda limit: sectors[:limit])
    monkeypatch.setattr(
        services,
        "fetch_sector_constituents",
        lambda sector_type, code: constituents[code],
    )

    def fake_score_cached_symbol(db, symbol, name):
        return {
            "symbol": symbol,
            "name": name,
            "status": "ok",
            "total_score": 80 if symbol == "300001" else 70,
            "signal": "watch",
            "trade_date": "2025-01-02",
            "close": 10.0,
            "available_factors_weight_pct": 100,
            "patterns": [],
        }

    monkeypatch.setattr(services, "score_cached_symbol", fake_score_cached_symbol)

    with Session(engine) as db:
        db.add_all(
            [
                DailyBar(
                    symbol=symbol,
                    trade_date=date(2025, 1, 2),
                    open=10,
                    high=11,
                    low=9,
                    close=10,
                    volume=1000,
                )
                for symbol in ("300001", "300003")
            ]
        )
        db.commit()

        result = services.active_sector_top_stocks(db, limit=1, sector_limit=2)

    assert result["candidate_count"] == 3
    assert result["scored_count"] == 2
    assert result["qualified_count"] == 1
    assert result["uncached_count"] == 1
    assert result["stocks"][0]["symbol"] == "300001"
    assert result["stocks"][0]["total_score"] > 70
    assert all(stock["total_score"] > 70 for stock in result["stocks"])
    assert len(result["stocks"][0]["sectors"]) == 2
    assert [sector["cached_count"] for sector in result["sectors"]] == [2, 1]


def test_cached_sector_score_does_not_persist_scan_but_regular_scan_does(monkeypatch):
    bars = pd.DataFrame(
        {"trade_date": [date(2025, 1, 2)] * services.settings.min_history_days}
    )
    score = {
        "total_score": 75,
        "signal": "watch",
        "factor_scores": {},
        "metrics": {"close": 10.0},
        "available_factors_weight_pct": 100,
        "patterns": [],
        "explanation": [],
    }
    saved_scans = []
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: bars)
    monkeypatch.setattr(services, "add_indicators", lambda frame: frame)
    monkeypatch.setattr(services, "score_latest", lambda frame: score)
    monkeypatch.setattr(
        services,
        "save_scan",
        lambda db, symbol, trade_date, result: saved_scans.append(symbol),
    )

    services.score_cached_symbol(None, "300001", "股票1")
    assert saved_scans == []

    services.scan_symbol(None, SimpleNamespace(symbol="300001", name="股票1"))
    assert saved_scans == ["300001"]
