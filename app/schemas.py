from datetime import date
from typing import Literal
from pydantic import BaseModel, Field


class StockCreate(BaseModel):
    symbol: str = Field(pattern=r"^\d{6}$")
    name: str | None = None
    group: str = "watchlist"
    quantity: int = Field(default=0, ge=0)
    cost_price: float | None = Field(default=None, gt=0)


class StockOut(BaseModel):
    symbol: str
    name: str | None
    group: str
    quantity: int
    cost_price: float | None
    enabled: bool

    model_config = {"from_attributes": True}


class ScanOut(BaseModel):
    symbol: str
    name: str | None
    trade_date: date
    close: float
    total_score: float
    signal: str
    factor_scores: dict[str, float | None]
    available_factors_weight_pct: float | None = None
    coverage_group: Literal["full", "high", "medium", "low"] | None = None
    patterns: list[str] = Field(default_factory=list)
    explanation: list[str]


class BacktestTradeOut(BaseModel):
    entry_date: date
    exit_date: date
    entry_price: float
    exit_price: float
    pnl: float
    return_pct: float
    exit_reason: str


class BacktestChartPointOut(BaseModel):
    trade_date: date
    close: float
    mb: float | None = None
    ub: float | None = None
    lb: float | None = None
    buy: bool = False
    sell: bool = False
    buy_price: float | None = None
    sell_price: float | None = None


class AdviceCheckOut(BaseModel):
    name: str
    passed: bool | None = None
    description: str


class TodayAdviceOut(BaseModel):
    action: str
    title: str
    detail: str
    checks: list[AdviceCheckOut] = Field(default_factory=list)
    signal_date: date
    position_quantity: int
    suggested_quantity: int
    score: float | None = None
    entry_threshold: int | None = None
    exit_threshold: int | None = None
    execution: str


class BacktestOut(BaseModel):
    symbol: str
    stock_name: str | None = None
    strategy: str
    entry_rule: str
    exit_rule: str
    execution: str
    initial_capital: float
    ending_equity: float
    total_return_pct: float
    annualized_return_pct: float
    max_drawdown_pct: float
    win_rate_pct: float | None
    profit_loss_ratio: float | None
    sharpe_ratio: float | None = None
    trade_count: int
    winning_trades: int
    losing_trades: int
    cost_per_side_pct: float
    commission_rate_pct: float | None = None
    stamp_tax_rate_pct: float | None = None
    slippage_rate_pct: float | None = None
    fundamental_filter_applied: bool | None = None
    start_date: date
    end_date: date
    trades: list[BacktestTradeOut]
    chart_data: list[BacktestChartPointOut] | None = None
    today_advice: TodayAdviceOut | None = None


class BacktestRecommendationOut(BaseModel):
    entry_score_threshold: int
    exit_score_threshold: int
    tested_combinations: int
    estimated_total_return_pct: float
    backtest: BacktestOut


IndustryRotationPeriod = Literal["1d", "3d", "5d", "10d", "20d"]


class IndustryFlowMetricsOut(BaseModel):
    rank: float | None = None
    pct_change: float | None = None
    inflow_yi: float | None = None
    outflow_yi: float | None = None
    net_inflow_yi: float | None = None


class IndustryRotationOut(BaseModel):
    industry: str
    industry_index: float | None = None
    company_count: int | None = None
    leading_stock: str | None = None
    leading_stock_pct_change: float | None = None
    periods: dict[IndustryRotationPeriod, IndustryFlowMetricsOut] = Field(
        default_factory=dict
    )
    rotation_signal: str
    flow_signal: str
    startup: bool = False
    startup_detail: str = "数据不足"
    persistence_score: int | None = None
    persistence_label: str = "数据不足"
    persistence_detail: str = "至少需要3/5/10/20日涨跌与资金流数据"


class IndustryRotationPeriodOptionOut(BaseModel):
    key: IndustryRotationPeriod
    label: str


class IndustryRotationPeriodStatusOut(BaseModel):
    label: str
    available: bool
    industry_count: int
    error: str | None = None


class IndustryRotationReviewOut(BaseModel):
    as_of_date: date
    data_source: str
    flow_unit: str
    period_options: list[IndustryRotationPeriodOptionOut]
    period_status: dict[IndustryRotationPeriod, IndustryRotationPeriodStatusOut]
    industry_count: int
    industries: list[IndustryRotationOut]
