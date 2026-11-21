from datetime import date
from io import BytesIO

from openpyxl import load_workbook
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import services
from app.db import Base
from app.exports import (
    create_backtest_filename,
    create_backtest_workbook,
    create_industry_rotation_filename,
    create_industry_rotation_workbook,
)
from app.models import Stock
from app.schemas import BacktestOut, IndustryRotationReviewOut


def test_backtest_workbook_contains_summary_and_trade_sheets():
    result = BacktestOut(
        symbol="300043",
        stock_name="星辉娱乐",
        strategy="score_threshold",
        entry_rule="score >= 70",
        exit_rule="score < 45",
        execution="next_open",
        initial_capital=10_000,
        ending_equity=11_000,
        total_return_pct=10,
        annualized_return_pct=12,
        max_drawdown_pct=-5,
        win_rate_pct=100,
        profit_loss_ratio=None,
        trade_count=1,
        winning_trades=1,
        losing_trades=0,
        cost_per_side_pct=0.1,
        start_date=date(2025, 1, 1),
        end_date=date(2025, 12, 31),
        trades=[
            {
                "entry_date": date(2025, 2, 1),
                "exit_date": date(2025, 3, 1),
                "entry_price": 10,
                "exit_price": 11,
                "pnl": 1000,
                "return_pct": 10,
                "exit_reason": "end_of_period",
            }
        ],
    )

    workbook_data = create_backtest_workbook(result)
    workbook = load_workbook(BytesIO(workbook_data.getvalue()), data_only=True)

    assert workbook.sheetnames == ["回测汇总", "逐笔交易"]
    summary = workbook["回测汇总"]
    assert summary["B3"].value == "星辉娱乐"
    assert summary["B9"].value == 1000
    assert summary["B4"].value == "score >= 70"
    trades = workbook["逐笔交易"]
    assert trades["A2"].value.date() == date(2025, 2, 1)
    assert trades["G2"].value == "期末清算"
    assert "星辉娱乐" in create_backtest_filename(result)


def test_industry_rotation_workbook_contains_all_period_columns():
    periods = ("1d", "3d", "5d", "10d", "20d")
    result = IndustryRotationReviewOut(
        as_of_date=date(2026, 11, 21),
        data_source="同花顺行业资金流",
        flow_unit="亿元",
        period_options=[
            {"key": period, "label": label}
            for period, label in zip(periods, ("即时", "3日", "5日", "10日", "20日"))
        ],
        period_status={
            period: {
                "label": label,
                "available": True,
                "industry_count": 1,
                "error": None,
            }
            for period, label in zip(periods, ("即时", "3日", "5日", "10日", "20日"))
        },
        industry_count=1,
        industries=[
            {
                "industry": "=行业公式",
                "industry_index": 1234.5,
                "company_count": 12,
                "leading_stock": "测试股",
                "leading_stock_pct_change": 3.2,
                "periods": {
                    "3d": {
                        "rank": 2,
                        "pct_change": 1.5,
                        "inflow_yi": 10,
                        "outflow_yi": 4,
                        "net_inflow_yi": 6,
                    }
                },
                "rotation_signal": "轮动偏强",
                "flow_signal": "持续净流入",
            }
        ],
    )

    workbook_data = create_industry_rotation_workbook(result)
    workbook = load_workbook(BytesIO(workbook_data.getvalue()), data_only=True)

    assert workbook.sheetnames == ["复盘汇总", "行业轮动"]
    assert workbook["复盘汇总"]["B2"].value == "2026-11-21"
    industry_sheet = workbook["行业轮动"]
    assert industry_sheet["A2"].value == "'=行业公式"
    assert industry_sheet["K2"].value == 2
    assert industry_sheet["O2"].value == 6
    assert industry_sheet["AF2"].value == "持续净流入"
    assert create_industry_rotation_filename(result) == "industry-rotation-2026-11-21.xlsx"


def test_backtest_services_attach_stock_name(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: pd.DataFrame([{"close": 10}]))
    monkeypatch.setattr(
        services,
        "backtest_bars",
        lambda *args, **kwargs: {"strategy": "score_threshold"},
    )
    monkeypatch.setattr(
        services,
        "recommend_backtest_conditions",
        lambda *args, **kwargs: {
            "entry_score_threshold": 70,
            "exit_score_threshold": 45,
            "tested_combinations": 5050,
            "estimated_total_return_pct": 12,
        },
    )

    with Session(engine) as db:
        db.add(Stock(symbol="300043", name="星辉娱乐"))
        db.commit()

        regular_result = services.backtest_symbol(db, "300043")
        recommendation = services.recommend_backtest_symbol(db, "300043")

    assert regular_result["stock_name"] == "星辉娱乐"
    assert recommendation["backtest"]["stock_name"] == "星辉娱乐"
