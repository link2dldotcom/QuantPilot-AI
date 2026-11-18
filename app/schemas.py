from datetime import date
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
    trade_count: int
    winning_trades: int
    losing_trades: int
    cost_per_side_pct: float
    start_date: date
    end_date: date
    trades: list[BacktestTradeOut]


class BacktestRecommendationOut(BaseModel):
    entry_score_threshold: int
    exit_score_threshold: int
    tested_combinations: int
    estimated_total_return_pct: float
    backtest: BacktestOut
