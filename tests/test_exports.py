from datetime import date
from io import BytesIO

from openpyxl import load_workbook
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import services
from app.db import Base
from app.exports import create_backtest_filename, create_backtest_workbook
from app.models import Stock
from app.schemas import BacktestOut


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
