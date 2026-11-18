import pandas as pd

from app import data_provider


def test_fetch_supplemental_factors_normalizes_and_joins_api_data(monkeypatch):
    observed = {}
    dates = pd.date_range("2025-01-02", periods=6).strftime("%Y-%m-%d").tolist()

    def fake_chip(**kwargs):
        observed["chip"] = kwargs
        return pd.DataFrame(
            {"日期": dates, "70集中度": ["0.12"] * 6}
        )

    def fake_flow(**kwargs):
        observed["flow"] = kwargs
        return pd.DataFrame(
            {"日期": dates[:5], "主力净流入-净额": ["1000"] * 5}
        )

    monkeypatch.setattr(data_provider.ak, "stock_cyq_em", fake_chip)
    monkeypatch.setattr(
        data_provider.ak, "stock_fund_flow_individual_hist_em", fake_flow
    )

    result, errors = data_provider.fetch_supplemental_factors("300043")

    assert errors == []
    assert observed["chip"]["symbol"] == "300043"
    assert observed["flow"] == {"symbol": "300043", "market": "sz"}
    assert result.iloc[0]["trade_date"] == pd.Timestamp("2025-01-02").date()
    assert result.iloc[0]["chip_concentration_70"] == 0.12
    assert result.iloc[0]["main_net_inflow"] == 1000
    assert len(result) == 6
