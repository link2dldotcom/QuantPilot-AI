from datetime import date

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db import Base
from app.models import DailyBar
from app.repository import load_bars, save_supplemental_factors


def test_supplemental_factor_storage_round_trips_by_symbol_and_date():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with Session(engine) as db:
        db.add(
            DailyBar(
                symbol="300043",
                trade_date=date(2025, 1, 2),
                open=10,
                high=11,
                low=9,
                close=10.5,
                volume=1000,
                amount=10000,
                turnover_rate=1,
                pct_change=0,
            )
        )
        db.commit()
        save_supplemental_factors(
            db,
            "300043",
            pd.DataFrame(
                {
                    "trade_date": [date(2025, 1, 2)],
                    "chip_concentration_70": [0.12],
                    "main_net_inflow": [500],
                }
            ),
        )

        result = load_bars(db, "300043")

    assert result.iloc[0]["chip_concentration_70"] == 0.12
    assert result.iloc[0]["main_net_inflow"] == 500
