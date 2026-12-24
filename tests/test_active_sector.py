from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import data_provider, services
from app.db import Base
from app.models import Stock


def test_fetch_industry_fund_flow_normalizes_immediate_data(monkeypatch):
    observed = {}

    def fake_industry_flow(symbol):
        observed["symbol"] = symbol
        return pd.DataFrame(
            {
                "序号": [1],
                "行业": ["行业A"],
                "行业指数": ["1234.5"],
                "行业-涨跌幅": ["2.5%"],
                "流入资金": ["100.2"],
                "流出资金": ["80.1"],
                "净额": ["20.1"],
                "公司家数": ["50"],
                "领涨股": ["000001"],
                "领涨股-涨跌幅": ["9.9%"],
            }
        )

    monkeypatch.setattr(
        data_provider.ak, "stock_fund_flow_industry_ths", fake_industry_flow
    )

    result = data_provider.fetch_industry_fund_flow("1d")

    assert observed["symbol"] == "即时"
    assert result.iloc[0]["industry"] == "行业A"
    assert result.iloc[0]["pct_change"] == 2.5
    assert result.iloc[0]["net_inflow_yi"] == 20.1
    assert result.iloc[0]["leading_stock"] == "000001"


def test_fetch_industry_fund_flow_uses_period_columns_and_rejects_bad_period(
    monkeypatch,
):
    observed = {}

    def fake_industry_flow(symbol):
        observed["symbol"] = symbol
        return pd.DataFrame(
            {
                "序号": [1],
                "行业": ["行业A"],
                "行业指数": [1234.5],
                "阶段涨跌幅": ["-1.2%"],
                "流入资金": ["--"],
                "流出资金": ["5.0"],
                "净额": ["-5.0"],
                "公司家数": [50],
            }
        )

    monkeypatch.setattr(
        data_provider.ak, "stock_fund_flow_industry_ths", fake_industry_flow
    )

    result = data_provider.fetch_industry_fund_flow("5d")

    assert observed["symbol"] == "5日排行"
    assert result.iloc[0]["pct_change"] == -1.2
    assert result.iloc[0]["inflow_yi"] is None
    assert result.iloc[0]["net_inflow_yi"] == -5.0
    with pytest.raises(ValueError, match="Unsupported"):
        data_provider.fetch_industry_fund_flow("2d")


def test_fetch_industry_fund_flow_falls_back_to_direct_ths(monkeypatch):
    def failing_akshare(symbol):
        raise AttributeError("'NoneType' object has no attribute 'text'")

    monkeypatch.setattr(
        data_provider.ak, "stock_fund_flow_industry_ths", failing_akshare
    )
    monkeypatch.setattr(
        data_provider,
        "_fetch_ths_industry_flow_raw",
        lambda period: pd.DataFrame(
            {
                "序号": [1, 2],
                "行业": ["行业A", "行业B"],
                "行业指数": [1234.5, 2345.6],
                "涨跌幅": ["2.5%", "-1.0%"],
                "流入资金(亿)": ["100.2", "20.0"],
                "流出资金(亿)": ["80.1", "25.0"],
                "净额(亿)": ["20.1", "-5.0"],
                "公司家数": [50, 30],
                "领涨股": ["000001", "600000"],
                "涨跌幅.1": ["9.9%", "-2.0%"],
                "当前价(元)": [10.0, 5.0],
            }
        ),
    )

    result = data_provider.fetch_industry_fund_flow("1d")

    assert list(result["industry"]) == ["行业A", "行业B"]
    assert result.iloc[0]["pct_change"] == 2.5
    assert result.iloc[0]["net_inflow_yi"] == 20.1
    assert result.iloc[1]["leading_stock_pct_change"] == -2.0


def test_industry_startup_signal_flags_new_rally():
    periods = {
        "1d": {"rank": 6, "pct_change": 2.4, "net_inflow_yi": 3.2},
        "5d": {"pct_change": -1.2},
        "20d": {"pct_change": 0.5},
    }

    info = services._industry_startup_signal(periods)

    assert info["startup"] is True
    assert "第6名" in info["startup_detail"]


def test_industry_startup_signal_ignores_established_rally():
    periods = {
        "1d": {"rank": 6, "pct_change": 2.4, "net_inflow_yi": 3.2},
        "5d": {"pct_change": 4.0},
        "20d": {"pct_change": 8.0},
    }

    info = services._industry_startup_signal(periods)

    assert info["startup"] is False


def test_industry_startup_signal_marks_missing_data():
    info = services._industry_startup_signal({"1d": {"rank": None}})

    assert info["startup"] is False
    assert info["startup_detail"] == "数据不足"


def test_fetch_stock_name_reads_company_short_name(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_individual_info_em",
        lambda symbol: pd.DataFrame(
            {"item": ["股票代码", "股票简称"], "value": [symbol, "示例公司"]}
        ),
    )

    assert data_provider.fetch_stock_name("300001") == "示例公司"


def test_fetch_board_stocks_filters_board_constituents(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_industry_cons_em",
        lambda symbol: pd.DataFrame(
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

    result = data_provider.fetch_board_stocks("半导体")

    assert [item["symbol"] for item in result] == [
        "000001",
        "003001",
        "300001",
        "301001",
        "600001",
        "688001",
        "830001",
    ]
    assert all(item["board"] == "半导体" for item in result)


def test_fetch_industry_boards_returns_sorted_names(monkeypatch):
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_industry_name_em",
        lambda: pd.DataFrame(
            {
                "板块名称": ["半导体", "白酒", "半导体"],
                "板块代码": ["BK1036", "BK0896", "BK1036"],
            }
        ),
    )

    result = data_provider.fetch_industry_boards()

    assert result["data_source"] == "eastmoney"
    assert result["warning"] is None
    assert [item["name"] for item in result["boards"]] == sorted(["半导体", "白酒"])
    assert [item["code"] for item in result["boards"]] == ["BK1036", "BK0896"]


def _raise_runtime_error(*args, **kwargs):
    raise RuntimeError("provider unavailable")


def test_fetch_industry_boards_falls_back_to_sina(monkeypatch):
    monkeypatch.setattr(data_provider, "_sina_industry_cache", None)
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_industry_name_em",
        _raise_runtime_error,
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_sector_spot",
        lambda indicator: pd.DataFrame(
            {
                "label": ["new_blhy", "new_dlhy"],
                "板块": ["玻璃行业", "电力行业"],
            }
        ),
    )

    result = data_provider.fetch_industry_boards()

    assert result["data_source"] == "sina"
    assert result["data_source_label"] == "新浪"
    assert {item["name"] for item in result["boards"]} == {"玻璃行业", "电力行业"}
    assert result["warning"] and "东方财富" in result["warning"]


def test_fetch_board_stocks_falls_back_to_sina(monkeypatch):
    monkeypatch.setattr(data_provider, "_sina_industry_cache", None)
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_industry_cons_em",
        _raise_runtime_error,
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_sector_spot",
        lambda indicator: pd.DataFrame(
            {"label": ["new_blhy"], "板块": ["玻璃行业"]}
        ),
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_sector_detail",
        lambda sector: pd.DataFrame(
            {
                "code": ["600176", "000001", "300001"],
                "name": ["中国巨石", "ST示例", "创业一"],
            }
        ),
    )

    result = data_provider.fetch_board_stocks("玻璃行业")

    assert [item["symbol"] for item in result] == ["300001", "600176"]
    assert all(item["board"] == "玻璃行业" for item in result)
    assert all(item["source"] == "sina" for item in result)


def test_fetch_board_stocks_falls_back_to_baostock(monkeypatch):
    monkeypatch.setattr(data_provider, "_sina_industry_cache", None)
    monkeypatch.setattr(data_provider, "_baostock_industry_cache", None)
    monkeypatch.setattr(
        data_provider.ak,
        "stock_board_industry_cons_em",
        _raise_runtime_error,
    )
    monkeypatch.setattr(
        data_provider.ak,
        "stock_sector_spot",
        _raise_runtime_error,
    )
    monkeypatch.setattr(
        data_provider,
        "_baostock_industry_frame",
        lambda: pd.DataFrame(
            {
                "code": ["sh.600000", "sz.000001", "sz.300001"],
                "code_name": ["浦发银行", "平安银行", "创业一"],
                "industry": [
                    "J66货币金融服务",
                    "J66货币金融服务",
                    "C39计算机、通信和其他电子设备制造业",
                ],
            }
        ),
    )

    result = data_provider.fetch_board_stocks("货币金融服务")

    assert [item["symbol"] for item in result] == ["000001", "600000"]
    assert all(item["board"] == "货币金融服务" for item in result)
    assert all(item["source"] == "baostock" for item in result)


def test_sync_symbol_saves_missing_stock_name(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(services, "fetch_stock_name_with_fallback", lambda symbol: "示例公司")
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
        lambda symbol, bars=None: (pd.DataFrame(columns=["trade_date"]), []),
    )

    with Session(engine) as db:
        db.add(Stock(symbol="300001", name=None))
        db.commit()

        result = services.sync_symbol(db, "300001")

        assert result["name"] == "示例公司"
        assert result["status"] == "ok"
        assert db.get(Stock, "300001").name == "示例公司"


def test_board_ranking_returns_top_ten_strictly_over_80(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    symbols = [f"000{number:03d}" for number in range(1, 12)]
    symbols.append("300001")
    candidates = [
        {"symbol": symbol, "name": symbol, "board": "半导体"}
        for symbol in symbols
    ]
    monkeypatch.setattr(services, "fetch_board_stocks", lambda board: candidates)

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
        result = services.board_top_stocks(db, board="半导体")

    assert result["board"] == "半导体"
    assert result["candidate_count"] == 12
    assert result["scored_count"] == 11
    assert result["qualified_count"] == 11
    assert len(result["stocks"]) == 10
    assert result["stocks"][0]["symbol"] == "300001"
    assert all(stock["total_score"] > 80 for stock in result["stocks"])
    assert all(stock["board"] == "半导体" for stock in result["stocks"])
    assert result["managed_stock_count"] == 10
    with Session(engine) as db:
        managed_stocks = db.query(Stock).filter(Stock.enabled.is_(True)).all()
        assert len(managed_stocks) == 10
        assert db.get(Stock, "000002").group == "watchlist"
        assert db.get(Stock, "000001") is None
        holding = db.get(Stock, "300001")
        assert holding.group == "holding"
        assert holding.quantity == 100


def test_industry_rotation_review_merges_periods_and_classifies_rotation(
    monkeypatch,
):
    rows_by_period = {
        "1d": [
            ("行业A", 0.8, 2.0),
            ("行业B", -1.0, -3.0),
        ],
        "3d": [
            ("行业A", 2.5, 6.0),
            ("行业B", -2.0, -5.0),
        ],
        "5d": [
            ("行业A", 4.0, 8.0),
            ("行业B", -1.5, -4.0),
        ],
        "10d": [
            ("行业A", 1.0, 10.0),
            ("行业B", 3.0, 2.0),
        ],
        "20d": [
            ("行业A", -3.0, 15.0),
            ("行业B", 7.0, 4.0),
        ],
    }

    def fake_fetch_industry_fund_flow(period):
        return pd.DataFrame(
            [
                {
                    "rank": index + 1,
                    "industry": name,
                    "industry_index": 1000.0,
                    "pct_change": change,
                    "inflow_yi": net + 10,
                    "outflow_yi": 10.0,
                    "net_inflow_yi": net,
                    "company_count": 40,
                    "leading_stock": "000001" if period == "1d" else None,
                    "leading_stock_pct_change": 9.0 if period == "1d" else None,
                }
                for index, (name, change, net) in enumerate(rows_by_period[period])
            ]
        )

    monkeypatch.setattr(
        services, "fetch_industry_fund_flow", fake_fetch_industry_fund_flow
    )

    result = services.industry_rotation_review()
    industries = {item["industry"]: item for item in result["industries"]}

    assert result["data_source"] == "同花顺行业资金流"
    assert result["industry_count"] == 2
    assert all(status["available"] for status in result["period_status"].values())
    assert industries["行业A"]["periods"]["3d"]["net_inflow_yi"] == 6.0
    assert industries["行业A"]["rotation_signal"] == "短期转强"
    assert industries["行业A"]["flow_signal"] == "持续净流入"
    assert industries["行业A"]["persistence_label"] == "强持续"
    assert industries["行业A"]["persistence_score"] == 6
    assert industries["行业B"]["rotation_signal"] == "短期转弱"
    assert industries["行业B"]["flow_signal"] == "近期净流出"


def test_industry_rotation_review_exposes_unavailable_period(monkeypatch):
    def fake_fetch_industry_fund_flow(period):
        if period == "10d":
            raise RuntimeError("provider unavailable")
        return pd.DataFrame(
            [
                {
                    "rank": 1,
                    "industry": "行业A",
                    "pct_change": 1.0,
                    "net_inflow_yi": 2.0,
                }
            ]
        )

    monkeypatch.setattr(
        services, "fetch_industry_fund_flow", fake_fetch_industry_fund_flow
    )

    result = services.industry_rotation_review()

    assert result["period_status"]["10d"]["available"] is False
    assert result["period_status"]["10d"]["error"] == "provider unavailable"
    assert result["industries"][0]["periods"]["3d"]["pct_change"] == 1.0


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
        "coverage_group": "full",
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
